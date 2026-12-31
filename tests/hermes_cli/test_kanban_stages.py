"""Tests for intra-task stage pipelines."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def test_create_task_records_stages_in_order(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ship feature", assignee="default",
                             stages=["plan::write the plan", "execute::do the plan"])
        stages = kb.list_stages(conn, tid)
    assert [(s.ordinal, s.name, s.status) for s in stages] == [(0, "plan", "active"), (1, "execute", "pending")]
    assert stages[0].prompt == "write the plan"


def test_stage_validation_rejects_bad_specs(kanban_home):
    with kbc.connect() as conn:
        with pytest.raises(ValueError):
            kb.create_task(conn, title="t", stages=["no separator"])
        with pytest.raises(ValueError):
            kb.create_task(conn, title="t", stages=["::prompt only"])


def test_worker_goal_text_shows_only_the_active_stage(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ship feature", body="overall body", assignee="default",
                             stages=["plan::write the plan", "execute::do the plan"])
        text = kb.worker_goal_text(conn, kb.get_task(conn, tid))
    assert text.startswith("ship feature\n\noverall body")
    assert "[Stage 1/2: plan]" in text and "write the plan" in text
    assert "do the plan" not in text


def test_completing_a_stage_requeues_the_card_for_the_next_one(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ship feature", assignee="default",
                             stages=["plan::write the plan", "execute::do the plan"])
        assert kb.complete_task(conn, tid, result="plan written") is True
        task = kb.get_task(conn, tid)
        stages = kb.list_stages(conn, tid)
        assert task.status == "ready"
        assert task.result is None
        assert [(s.name, s.status) for s in stages] == [("plan", "done"), ("execute", "active")]
        assert stages[0].result == "plan written"
        kinds = [e.kind for e in kb.list_events(conn, tid)]
        assert "stage_completed" in kinds

        assert kb.complete_task(conn, tid, result="executed") is True
        assert kb.get_task(conn, tid).status == "done"
        assert [s.status for s in kb.list_stages(conn, tid)] == ["done", "done"]


def test_stage_advance_is_not_held_by_the_recent_success_guard(kanban_home):
    from hermes_cli.kanban_db_respawn_guard import check_respawn_guard
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="staged task", assignee="default",
                             stages=["plan::write the plan", "execute::do the plan"])
        assert kb.claim_task(conn, tid) is not None
        assert kb.complete_task(conn, tid, result="plan written") is True
        assert kb.get_task(conn, tid).status == "ready"
        assert check_respawn_guard(conn, tid, lane="ready") is None


def test_cli_stage_flag_and_show_output(kanban_home):
    out = kc.run_slash("create 'staged task' --stage 'plan::do planning' --stage 'exec::do exec'")
    assert out.startswith("Created ")
    staged_id = next(t["id"] for t in json.loads(kc.run_slash("list --json"))
                     if t["title"] == "staged task")
    shown = kc.run_slash(f"show {staged_id}")
    assert "Stages (2):" in shown
    assert "plan" in shown and "exec" in shown
