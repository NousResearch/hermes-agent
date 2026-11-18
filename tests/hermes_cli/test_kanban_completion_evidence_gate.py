from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_pr_acceptance_store import prepare_acceptance


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as connection:
        yield connection


def _claimed(conn, *, contract=None):
    task_id = kb.create_task(
        conn, title="evidence", assignee="coder", completion_contract=contract,
    )
    task = kb.claim_task(conn, task_id, claimer="worker")
    assert task is not None
    return task_id, task.current_run_id


@pytest.mark.parametrize("kwargs", [{}, {"summary": "summary is not evidence"}])
def test_non_review_close_requires_result_from_this_call(conn, kwargs):
    task_id, run_id = _claimed(conn)
    conn.execute("UPDATE tasks SET result = 'stored result' WHERE id = ?", (task_id,))
    conn.commit()
    with pytest.raises(kb.EmptyCompletionError, match="no result evidence"):
        kb.complete_task(conn, task_id, expected_run_id=run_id, **kwargs)
    assert kb.get_task(conn, task_id).status == "running"


@pytest.mark.parametrize("from_review", [False, True])
def test_real_adapter_contract_rejects_missing_marker(conn, from_review):
    task_id, run_id = _claimed(conn, contract="require_real_adapter: true")
    if from_review:
        assert kb.request_review(conn, task_id, summary="please look")
        run_id = None
    with pytest.raises(kb.RealAdapterEvidenceError, match="real-adapter"):
        kb.complete_task(
            conn, task_id, result="ordinary unit tests passed", expected_run_id=run_id,
        )
    assert kb.get_task(conn, task_id).status == ("review" if from_review else "running")


@pytest.mark.parametrize("result", [
    "real-adapter: gateway-e2e 0 passed",
    "real-adapter: gateway skipped\n12 passed",
])
def test_real_adapter_marker_rejects_zero_or_newline_glue(conn, result):
    task_id, run_id = _claimed(conn, contract="require_real_adapter: true")
    with pytest.raises(kb.RealAdapterEvidenceError):
        kb.complete_task(conn, task_id, result=result, expected_run_id=run_id)


def test_real_adapter_marker_accepts_single_line_positive_count(conn):
    task_id, run_id = _claimed(conn, contract="require_real_adapter: true")
    assert kb.complete_task(
        conn, task_id, result="  real-adapter: gateway end-to-end 12 passed!  ",
        expected_run_id=run_id,
    )


def test_review_without_real_adapter_contract_keeps_empty_result_exemption(conn):
    task_id, _ = _claimed(conn)
    assert kb.request_review(conn, task_id, summary="please look")
    assert kb.complete_task(conn, task_id)


def test_real_adapter_contract_is_local_only_acceptance(conn):
    task_id = kb.create_task(
        conn, title="adapter", completion_contract="require_real_adapter: true",
    )
    assert kb.get_task(conn, task_id).completion_contract == "require_real_adapter: true"
    assert prepare_acceptance(conn, task_id, None, None) is None
