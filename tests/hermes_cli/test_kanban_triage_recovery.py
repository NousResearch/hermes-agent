"""Coordinator recovery for a task parked by the unblock-loop breaker."""

from __future__ import annotations

import argparse
import threading
from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_graph as kbg
from hermes_cli import kanban_ops
from hermes_cli import profiles


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    monkeypatch.setattr(kanban_ops, "_kanban_config", lambda: {"orchestrator_profile": "coordinator"})
    monkeypatch.setattr(profiles, "current_profile_name", lambda *_args: "coordinator")
    return home


def _escalated_task(conn, *, assignee="worker"):
    """Reach triage through the real transient block/unblock recurrence guard."""
    task_id = kb.create_task(
        conn, title="existing work", body="preserve this body", assignee=assignee,
        completion_contract="NousResearch/hermes-agent",
    )
    conn.execute(
        "UPDATE tasks SET workflow_template_id = 'youtube', current_step_key = 'render' WHERE id = ?",
        (task_id,),
    )
    assert kb.block_task(conn, task_id, reason="quota unavailable", kind="transient")
    assert kb.unblock_task(conn, task_id)
    assert kb.block_task(conn, task_id, reason="quota unavailable", kind="transient")
    task = kb.get_task(conn, task_id)
    assert task.status == "triage"
    return task_id


def _recover(task_id, *, assignee="worker", reason="quota preflight now succeeds"):
    return kc.run_slash(
        f"recover-triage {task_id} --assignee {assignee} --reason '{reason}'"
    )


def test_coordinator_recovers_same_triage_task_and_preserves_history(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = _escalated_task(conn)
        parent = kb.create_task(conn, title="completed parent")
        assert kb.complete_task(conn, parent, result="done", force=True)
        child = kb.create_task(conn, title="dependent child")
        kb.link_tasks(conn, parent, task_id)
        kb.link_tasks(conn, task_id, child)
        before = kb.get_task(conn, task_id)
        before_events = kb.list_events(conn, task_id)
        before_runs = kb.list_runs(conn, task_id)
        before_parents = kb.parent_ids(conn, task_id)
        before_children = kb.child_ids(conn, task_id)

    output = _recover(task_id)

    with kbc.connect_closing() as conn:
        after = kb.get_task(conn, task_id)
        after_events = kb.list_events(conn, task_id)
        after_runs = kb.list_runs(conn, task_id)
    assert "Recovered" in output
    assert after.status == "ready"
    assert (after.id, after.title, after.body, after.assignee, after.completion_contract,
            after.workflow_template_id, after.current_step_key) == (
        before.id, before.title, before.body, before.assignee, before.completion_contract,
        before.workflow_template_id, before.current_step_key,
    )
    assert (after.block_kind, after.block_recurrences) == (
        before.block_kind, before.block_recurrences,
    )
    assert after.current_run_id is None
    assert after_events[:-1] == before_events
    assert after_events[-1].kind == "triage_recovered"
    assert after_events[-1].payload["actor"] == "coordinator"
    assert after_events[-1].payload["reason"] == "quota preflight now succeeds"
    breaker_event = next(event for event in reversed(before_events) if event.kind == "block_loop_detected")
    assert after_events[-1].payload["source_event_id"] == breaker_event.id
    assert after_runs == before_runs
    with kbc.connect_closing() as conn:
        assert kb.parent_ids(conn, task_id) == before_parents == [parent]
        assert kb.child_ids(conn, task_id) == before_children == [child]


def test_assigned_worker_and_noncoordinator_cannot_recover(kanban_home, monkeypatch):
    with kbc.connect_closing() as conn:
        task_id = _escalated_task(conn)

    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    assert "coordinator-only" in _recover(task_id).lower()
    monkeypatch.delenv("HERMES_KANBAN_TASK")
    monkeypatch.setattr(profiles, "current_profile_name", lambda *_args: "worker")
    assert "coordinator-only" in _recover(task_id).lower()
    with kbc.connect_closing() as conn:
        with pytest.raises(PermissionError, match="coordinator-only"):
            kbg.recover_transient_triage_task(
                conn, task_id, expected_assignee="worker", reason="direct call",
            )
    monkeypatch.setattr(profiles, "current_profile_name", lambda *_args: "coordinator")
    monkeypatch.setattr(kanban_ops, "_kanban_config", dict)
    assert "coordinator-only" in _recover(task_id).lower()

    with kbc.connect_closing() as conn:
        assert kb.get_task(conn, task_id).status == "triage"


def test_wrong_assignee_active_run_and_open_run_are_refused(kanban_home):
    with kbc.connect_closing() as conn:
        wrong_owner = _escalated_task(conn, assignee="worker")
        active_owner = _escalated_task(conn, assignee="worker")
        open_run = _escalated_task(conn, assignee="worker")
        conn.execute("UPDATE tasks SET assignee = 'different' WHERE id = ?", (wrong_owner,))
        # A malformed active owner is refused even when status is triage.
        conn.execute("UPDATE tasks SET current_run_id = 999 WHERE id = ?", (active_owner,))
        conn.execute(
            "INSERT INTO task_runs (task_id, profile, status, started_at) VALUES (?, 'worker', 'running', 1)",
            (open_run,),
        )
        conn.commit()

    assert "assignee" in _recover(wrong_owner).lower()
    assert "active run" in _recover(active_owner).lower()
    assert "active run" in _recover(open_run).lower()
    with kbc.connect_closing() as conn:
        assert all(kb.get_task(conn, tid).status == "triage" for tid in (wrong_owner, active_owner, open_run))


def test_unfinished_parent_and_non_breaker_triage_are_refused(kanban_home):
    with kbc.connect_closing() as conn:
        parent = kb.create_task(conn, title="unfinished parent")
        task_id = _escalated_task(conn)
        # link_tasks returns whether it demoted a ready child, not insertion success.
        kb.link_tasks(conn, parent_id=parent, child_id=task_id)
        assert kb.parent_ids(conn, task_id) == [parent]
        unrelated = kb.create_task(conn, title="manual triage", triage=True, assignee="worker")

    assert "unsatisfied parent" in _recover(task_id).lower()
    assert "block-loop" in _recover(unrelated).lower()
    with kbc.connect_closing() as conn:
        assert kb.get_task(conn, task_id).status == "triage"
        assert kb.get_task(conn, unrelated).status == "triage"


def test_recovery_cas_rejects_repeat_and_concurrent_second_transition(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = _escalated_task(conn)
    barrier = threading.Barrier(2)
    outcomes = []

    def recover():
        barrier.wait()
        with kbc.connect_closing() as conn:
            outcomes.append(kbg.recover_transient_triage_task(
                conn, task_id, expected_assignee="worker",
                reason="quota preflight now succeeds",
            ))

    workers = [threading.Thread(target=recover) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=10)
    assert all(not worker.is_alive() for worker in workers)
    assert sum(ok for ok, _error in outcomes) == 1
    with kbc.connect_closing() as conn:
        repeated, _error = kbg.recover_transient_triage_task(
            conn, task_id, expected_assignee="worker", reason="repeat",
        )
    assert not repeated

    with kbc.connect_closing() as conn:
        assert kb.get_task(conn, task_id).status == "ready"
        assert [event.kind for event in kb.list_events(conn, task_id)].count("triage_recovered") == 1


def test_public_cli_parser_and_existing_promote_contract_remain_unchanged(kanban_home):
    parser = argparse.ArgumentParser(prog="hermes")
    sub = parser.add_subparsers(dest="command")
    kc.build_parser(sub)
    args = parser.parse_args([
        "kanban", "recover-triage", "t_example", "--assignee", "worker", "--reason", "settled",
    ])
    assert args.kanban_action == "recover-triage"

    with kbc.connect_closing() as conn:
        blocked = kb.create_task(conn, title="blocked")
        assert kb.block_task(conn, blocked, reason="human", kind="needs_input")
        parent = kb.create_task(conn, title="unfinished parent")
        todo = kb.create_task(conn, title="todo", parents=[parent])
    assert "Promoted" in kc.run_slash(f"promote {blocked}")
    assert "unsatisfied parent" in kc.run_slash(f"promote {todo}").lower()
    with kbc.connect_closing() as conn:
        assert kb.get_task(conn, blocked).status == "ready"
        assert kb.get_task(conn, todo).status == "todo"
