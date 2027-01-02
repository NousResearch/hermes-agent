"""Unit tests for tools.kanban_callback Argus decisions."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from tools.kanban_callback import apply_argus_decision, apply_prometheus_decision


def _result(code=0, stdout="", stderr=""):
    return code, stdout, stderr


def test_argus_approve_comments_then_unblocks():
    cli = MagicMock(side_effect=[_result(), _result(stdout="Unblocked t_x")])
    with patch("tools.kanban_callback._run_kanban_cli", cli):
        outcome = apply_argus_decision("t_x", "approve", actor="David")

    assert outcome["commented"] is True
    assert outcome["unblocked"] is True
    assert cli.call_count == 2
    comment = cli.call_args_list[0].args
    unblock = cli.call_args_list[1].args
    assert comment[0:3] == ("argus", "comment", "t_x")
    assert "Approved via Telegram by David" in comment[3]
    assert comment[-2:] == ("--author", "telegram:argus:David")
    assert unblock == ("argus", "unblock", "t_x")


def test_argus_reject_comments_and_does_not_unblock():
    cli = MagicMock(return_value=_result())
    with patch("tools.kanban_callback._run_kanban_cli", cli):
        outcome = apply_argus_decision("t_x", "reject", actor="David")

    assert outcome["commented"] is True
    assert outcome["unblocked"] is False
    assert "remains blocked" in outcome["reason"]
    cli.assert_called_once()
    assert cli.call_args.args[0:3] == ("argus", "comment", "t_x")
    assert "Declined via Telegram by David" in cli.call_args.args[3]


def test_argus_comment_failure_is_reported_without_unblock():
    cli = MagicMock(return_value=_result(code=1, stderr="unknown task"))
    with patch("tools.kanban_callback._run_kanban_cli", cli):
        outcome = apply_argus_decision("t_missing", "approve", actor="David")

    assert outcome["commented"] is False
    assert outcome["unblocked"] is False
    assert "unknown task" in outcome["reason"]
    cli.assert_called_once()


@pytest.mark.parametrize("task_id", ["", "   ", None])
def test_argus_rejects_invalid_task_id(task_id):
    with pytest.raises(ValueError, match="task_id"):
        apply_argus_decision(task_id, "approve")


@pytest.mark.parametrize("decision", ["decline", "review", "", None])
def test_argus_rejects_unknown_decision(decision):
    with pytest.raises(ValueError, match="decision"):
        apply_argus_decision("t_x", decision)


def _db_cli(db_path: Path):
    """Tiny public-CLI-shaped adapter backed by a real isolated Kanban DB."""
    def run(profile: str, *args: str) -> tuple[int, str, str]:
        assert profile in {"argus", "prometheus"}
        with kbc.connect_closing(db_path=db_path) as conn:
            if args[0] == "comment":
                author_at = args.index("--author")
                kb.add_comment(conn, args[1], args[author_at + 1], args[2])
                return 0, "commented", ""
            if args[0] == "unblock":
                ok = kb.unblock_task(conn, args[1])
                return (0, "unblocked", "") if ok else (1, "", "not blocked")
        raise AssertionError(f"unexpected command: {args}")
    return run


@pytest.mark.parametrize(
    ("decision", "expected_status"),
    [("approve", "ready"), ("reject", "blocked")],
)
def test_argus_decision_smoke_flips_only_approval(
    tmp_path, monkeypatch, decision, expected_status
):
    """Real DB smoke test: approval resumes; decline remains blocked."""
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    db_path = tmp_path / "kanban.db"
    with kbc.connect_closing(db_path=db_path) as conn:
        task_id = kb.create_task(
            conn,
            title=f"Argus {decision} callback smoke",
            assignee="argus",
            initial_status="blocked",
        )

    with patch("tools.kanban_callback._run_kanban_cli", _db_cli(db_path)):
        outcome = apply_argus_decision(task_id, decision, actor="David")

    with kbc.connect_closing(db_path=db_path) as conn:
        task = kb.get_task(conn, task_id)
        comments = kb.list_comments(conn, task_id)
    assert task is not None and task.status == expected_status
    assert outcome["unblocked"] is (decision == "approve")
    assert comments and comments[-1].author == "telegram:argus:David"


# ---------------------------------------------------------------------------
# Prometheus decision tests (apply_prometheus_decision)
# ---------------------------------------------------------------------------


def test_prometheus_approve_comments_then_unblocks():
    cli = MagicMock(side_effect=[_result(), _result(stdout="Unblocked t_x")])
    with patch("tools.kanban_callback._run_kanban_cli", cli):
        outcome = apply_prometheus_decision("t_x", "approve", actor="David")

    assert outcome["commented"] is True
    assert outcome["unblocked"] is True
    assert cli.call_count == 2
    comment = cli.call_args_list[0].args
    unblock = cli.call_args_list[1].args
    assert comment[0:3] == ("prometheus", "comment", "t_x")
    assert "Approved via Telegram by David" in comment[3]
    assert comment[-2:] == ("--author", "telegram:prometheus:David")
    assert unblock == ("prometheus", "unblock", "t_x")


def test_prometheus_reject_comments_and_does_not_unblock():
    cli = MagicMock(return_value=_result())
    with patch("tools.kanban_callback._run_kanban_cli", cli):
        outcome = apply_prometheus_decision("t_x", "reject", actor="David")

    assert outcome["commented"] is True
    assert outcome["unblocked"] is False
    assert "remains blocked" in outcome["reason"]
    cli.assert_called_once()
    assert cli.call_args.args[0:3] == ("prometheus", "comment", "t_x")
    assert "Declined via Telegram by David" in cli.call_args.args[3]


def test_prometheus_comment_failure_is_reported_without_unblock():
    cli = MagicMock(return_value=_result(code=1, stderr="unknown task"))
    with patch("tools.kanban_callback._run_kanban_cli", cli):
        outcome = apply_prometheus_decision("t_missing", "approve", actor="David")

    assert outcome["commented"] is False
    assert outcome["unblocked"] is False
    assert "unknown task" in outcome["reason"]
    cli.assert_called_once()


@pytest.mark.parametrize("decision", ["approve", "reject"])
def test_prometheus_decision_smoke_flips_only_approval(
    tmp_path, monkeypatch, decision
):
    """Real DB smoke test: approval resumes; decline remains blocked."""
    from tools import kanban_callback

    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    expected_status = "ready" if decision == "approve" else "blocked"

    db_path = tmp_path / "kanban.db"
    with kbc.connect_closing(db_path=db_path) as conn:
        task_id = kb.create_task(
            conn,
            title=f"Prometheus {decision} callback smoke",
            assignee="prometheus",
            initial_status="blocked",
        )

    with patch("tools.kanban_callback._run_kanban_cli", _db_cli(db_path)):
        outcome = kanban_callback.apply_prometheus_decision(task_id, decision, actor="David")

    with kbc.connect_closing(db_path=db_path) as conn:
        task = kb.get_task(conn, task_id)
        comments = kb.list_comments(conn, task_id)
    assert task is not None and task.status == expected_status
    assert outcome["unblocked"] is (decision == "approve")
    assert comments and comments[-1].author == "telegram:prometheus:David"
