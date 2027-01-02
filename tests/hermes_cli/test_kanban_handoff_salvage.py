"""Recover a managed worker's own reply without treating it as a formal handoff."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import session_kanban
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_worker_client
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
    return max(kb.list_runs(conn, tid), key=lambda run: run.id)


def _managed_exit(conn, tid, pid, text, monkeypatch, capsys, *, lost=False):
    path = kb.kanban_db_path()
    task = kb.claim_task(conn, tid, claimer=f"{kb._host_prefix()}w{pid}")
    assert task is not None and task.current_run_id is not None
    context = {"db": str(path), "task_id": tid, "run_id": task.current_run_id, "claim_lock": task.claim_lock}
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (pid, tid))
        kb._append_event(conn, tid, "worker_bound", {"pid": os.getpid(), "claim_lock": task.claim_lock},
                         run_id=task.current_run_id)
    monkeypatch.setattr(session_kanban, "_run_task_turns",
                        lambda *_args: {"completed": True, "final_response": text})
    policy = json.dumps(context)
    session_kanban.run_worker_turns(SimpleNamespace(), {"policy": {"kanban_json": policy}}, [])
    assert session_kanban.worker_result(path, context)["exit_code"] == 0
    if lost:
        session_kanban.record_worker_loss(SimpleNamespace(kanban_json=policy), "test worker lost", bound=True)

    capsys.readouterr()
    monkeypatch.setattr(kanban_worker_client, "_submit", lambda: kanban_worker_client._exit_code(
        {"status": "terminal"}, context, path,
    ))
    assert kanban_worker_client.main() == 0
    captured = capsys.readouterr()
    log = kb.worker_log_path(tid)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(captured.out + captured.err)
    kbd.detect_crashed_workers(conn)
    return kb.get_run(conn, task.current_run_id)


@pytest.mark.parametrize("text", [
    "HANDOFF-START " + "evidence line. " * 120 + "HANDOFF-END",
    "交接开头：" + "已验证的工作结果。" * 175 + "\n这是交接结尾。",
], ids=["long-english", "multibyte-over-log-window"])
def test_clean_exit_keeps_the_whole_final_text_as_run_summary(kanban_home, monkeypatch, capsys, text):
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Managed handoff", assignee="worker")
        run = _managed_exit(conn, tid, 72001, text, monkeypatch, capsys)
        assert run.metadata["protocol_violation"] is True
        assert kb.get_task(conn, tid).status == "ready"  # saved evidence is not completion
        assert text in (run.summary or "")
        assert text in kb.build_worker_context(conn, tid)
        assert text[:30] not in run.error
        assert len(run.metadata["worker_output"]) <= 400


@pytest.mark.parametrize("text", [
    "", "   \n  ", "This attempt verified it.\nTest summary.",
], ids=["empty", "whitespace", "multiline"])
def test_clean_exit_summary_keeps_only_the_attempts_own_output(kanban_home, monkeypatch, capsys, text):
    previous = "The earlier draft is not verified."
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Retry with a handoff", assignee="worker")
        first = _managed_exit(conn, tid, 72002, previous, monkeypatch, capsys)
        second = _managed_exit(conn, tid, 72003, text, monkeypatch, capsys)
        assert previous in (first.summary or "")
        assert second.outcome == "crashed" and kb.get_task(conn, tid).status == "ready"
        attempt2 = kb.build_worker_context(conn, tid).split("### Attempt 2", 1)[1]
        assert previous not in attempt2
        if text.strip():
            assert text in (second.summary or "") and text in attempt2
        else:
            assert second.summary is None and "worker_output" not in second.metadata


def test_worker_loss_is_not_promoted_to_recovered_handoff(kanban_home, monkeypatch, capsys):
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Lost worker", assignee="worker")
        run = _managed_exit(conn, tid, 72004, "Partial work before worker loss.", monkeypatch, capsys, lost=True)
        assert run.outcome == "crashed" and "worker_lost" in run.metadata
        assert "protocol_violation" not in run.metadata
        assert "Partial work before worker loss." in run.error
        assert run.summary is None


def test_legacy_log_without_managed_result_is_diagnostic_only(kanban_home):
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Legacy log", assignee="worker")
        _exit_with_text(conn, tid, 72005, 0, "Log detail without an exact run receipt.")
        kbd.detect_crashed_workers(conn)

        run = _last_run(conn, tid)
        assert run.metadata["protocol_violation"] is True
        assert "Log detail without an exact run receipt." in run.error
        assert run.summary is None


def test_oversize_managed_reply_names_omission_and_keeps_both_ends(kanban_home, monkeypatch, capsys):
    secret_tail = "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    secret = "ghp_" + secret_tail
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Oversize reply", assignee="worker")
        # Place the secret across the 1741-char front cut so redaction must run before slicing.
        prefix = "HANDOFF-START\n" + "内容" * 854
        text = f"{prefix} token {secret} " + "内容" * 1_600 + "\nHANDOFF-END"
        assert secret_tail[:8] in text[:1741]
        run = _managed_exit(conn, tid, 72006, text, monkeypatch, capsys)
        assert "HANDOFF-START" in (run.summary or "") and "HANDOFF-END" in run.summary
        assert "[middle omitted]" in run.summary
        assert secret_tail[:8] not in run.summary
        assert len(run.summary.split("\n", 1)[1]) <= 3500


def test_formal_handoff_does_not_store_unfiled_reply(kanban_home, monkeypatch):
    path = kb.kanban_db_path()
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="Formal handoff", assignee="worker")
        task = kb.claim_task(conn, tid, claimer=f"{kb._host_prefix()}w72008")
        assert task is not None and task.current_run_id is not None
        context = {"db": str(path), "task_id": tid, "run_id": task.current_run_id, "claim_lock": task.claim_lock}
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "worker_bound", {"pid": os.getpid(), "claim_lock": task.claim_lock},
                             run_id=task.current_run_id)

        def _complete_and_reply(*_args):
            assert kb.complete_task(conn, tid, summary="formal handoff", expected_run_id=task.current_run_id)
            return {"completed": True, "final_response": "verbose commentary " * 60}

        monkeypatch.setattr(session_kanban, "_run_task_turns", _complete_and_reply)
        session_kanban.run_worker_turns(SimpleNamespace(), {"policy": {"kanban_json": json.dumps(context)}}, [])
        result = session_kanban.worker_result(path, context)
        assert result["exit_code"] == 0
        assert "unfiled_reply" not in result
        assert kb.get_run(conn, task.current_run_id).summary == "formal handoff"


def test_crash_without_clean_exit_gets_no_summary(kanban_home):
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        _exit_with_text(conn, tid, 72007, 1, "boom")
        kbd.detect_crashed_workers(conn)
        run = _last_run(conn, tid)
        assert run.summary is None
