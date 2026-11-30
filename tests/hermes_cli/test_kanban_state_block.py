"""The four legal states of the workspace state block in ``build_worker_context``.

A worker appends ``<workspace>/.kanban-state.md`` before its terminal
``kanban_complete``/``kanban_block`` so the next attempt does not cold-start.
The renderer must handle: absent (no section), fresh (stamped, no stale label),
stale (written before the last attempt started) and oversize (4 KB cap).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

HEADING = "## State block from the last attempt"
STALE_LINE = "stale: written before the last attempt started"


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _task_with_closed_attempt(conn, workspace: Path) -> str:
    """A ``dir`` task with one closed run, started just before the state file."""
    task_id = kb.create_task(
        conn,
        title="state block",
        assignee="implementer",
        workspace_kind="dir",
        workspace_path=str(workspace),
    )
    kb._synthesize_ended_run(conn, task_id, outcome="completed", summary="attempt 1")
    return task_id


def test_absent_state_block_adds_no_section(kanban_home, tmp_path):
    conn = kbc.connect()
    try:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        task_id = _task_with_closed_attempt(conn, workspace)

        ctx = kb.build_worker_context(conn, task_id)

        # The prior-attempts section proves the renderer ran on a real attempt.
        assert "## Prior attempts on this task" in ctx
        assert "State block" not in ctx
    finally:
        conn.close()


def test_fresh_state_block_is_rendered_with_mtime_stamp(kanban_home, tmp_path):
    conn = kbc.connect()
    try:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        task_id = _task_with_closed_attempt(conn, workspace)
        state = workspace / ".kanban-state.md"
        state.write_text(
            "- touched: /abs/path/hermes_cli/kanban_db_context.py\n"
            "- decision: render after prior attempts\n"
            "- next: run the kanban core tests\n",
            encoding="utf-8",
        )

        ctx = kb.build_worker_context(conn, task_id)

        assert HEADING in ctx
        assert STALE_LINE not in ctx
        mtime = int(state.stat().st_mtime)
        assert time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime)) in ctx
        # After the prior-attempts section, before the parent/history sections.
        assert ctx.index("## Prior attempts on this task") < ctx.index(HEADING)
        assert "- touched: /abs/path/hermes_cli/kanban_db_context.py" in ctx
    finally:
        conn.close()


def test_state_block_written_before_last_attempt_leads_with_stale(kanban_home, tmp_path):
    conn = kbc.connect()
    try:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        task_id = _task_with_closed_attempt(conn, workspace)
        state = workspace / ".kanban-state.md"
        state.write_text("- open question: which lane owns the retry?\n", encoding="utf-8")
        old = int(time.time()) - 3600
        os.utime(state, (old, old))

        ctx = kb.build_worker_context(conn, task_id)

        assert HEADING in ctx
        section = ctx.split(HEADING, 1)[1]
        assert section.lstrip().startswith(STALE_LINE)
        # The block is kept, not dropped.
        assert "- open question: which lane owns the retry?" in section
    finally:
        conn.close()


def test_oversize_state_block_is_capped_with_truncation_marker(kanban_home, tmp_path):
    conn = kbc.connect()
    try:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        task_id = _task_with_closed_attempt(conn, workspace)
        body = "x" * 9000 + "TAIL_MARKER"
        (workspace / ".kanban-state.md").write_text(body, encoding="utf-8")

        ctx = kb.build_worker_context(conn, task_id)

        assert HEADING in ctx
        assert f"… [truncated, {len(body) - 4096} chars omitted]" in ctx
        assert "TAIL_MARKER" not in ctx
    finally:
        conn.close()
