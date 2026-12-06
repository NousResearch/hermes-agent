"""A worker that exits cleanly without a terminal kanban call still hands off.

Its final text is the hand-off it never filed. The run row must keep it (whole, not a
400-char tail cut mid-sentence) so the board, a reviewer and the retry worker can read it.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    return home


def _exit_with_text(conn, tid: str, pid: int, rc: int, text: str) -> None:
    host = kb._claimer_id().split(":", 1)[0]
    kb.claim_task(conn, tid, claimer=f"{host}:w{pid}")
    conn.execute(
        "UPDATE tasks SET worker_pid=?, worker_started_at=NULL, started_at=? WHERE id=?",
        (pid, int(time.time()) - 120, tid),
    )
    conn.commit()
    log = kb.worker_log_path(tid)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{text}\n\nResume this session with:\n  hermes --resume x\n\n{KANBAN_WORKER_EXIT_TRAILER}{rc}\n")


def _last_run(conn, tid: str):
    return conn.execute(
        "SELECT summary, error FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)
    ).fetchone()


def test_clean_exit_keeps_the_whole_final_text_as_run_summary(kanban_home):
    text = "HANDOFF-START " + "evidence line. " * 120 + "HANDOFF-END"  # ~1.8k chars, over the old 400 cap
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        _exit_with_text(conn, tid, 72001, 0, text)
        kbd.detect_crashed_workers(conn)
        run = _last_run(conn, tid)
    assert "HANDOFF-START" in run["summary"] and "HANDOFF-END" in run["summary"]
    assert "HANDOFF-START" not in run["error"]  # the stored error stays the short tail
    assert len(run["error"]) < len(text) // 2


def test_crash_without_clean_exit_gets_no_summary(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        _exit_with_text(conn, tid, 72002, 1, "boom")
        kbd.detect_crashed_workers(conn)
        run = _last_run(conn, tid)
    assert run["summary"] is None
