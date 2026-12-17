"""Job listings reconcile stale queued summaries with durable delivery records."""

import pytest

from cron.delivery_queue import drain, enqueue
from cron.executions import create_execution, finish_execution
from cron.jobs import create_job, get_job, list_jobs, mark_job_run


@pytest.mark.parametrize(
    ("send_error", "queue_drained", "newer_run", "expected_status"),
    [
        (None, True, False, "ok"),
        ("recipient unavailable", True, False, "delivery_failed"),
        (None, False, False, "delivery_queued"),
        (None, True, True, "delivery_queued"),
    ],
    ids=["delivered", "refused", "still-queued", "newer-run"],
)
def test_list_jobs_uses_terminal_delivery_for_current_run(
    tmp_path, monkeypatch, send_error, queue_drained, newer_run, expected_status,
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    job = create_job("Send a report", "1h")
    execution_id = create_execution(job["id"], source="scheduler")["id"]
    finish_execution(execution_id, success=True, delivery_outcome="queued")
    enqueue(execution_id, job, "Report")

    if queue_drained:
        # The drain finishes before jobs.json records the canonical completion.
        assert drain(lambda *_: send_error, execution_id=execution_id) == 1
    assert mark_job_run(job["id"], success=True, status="delivery_queued", execution_id=execution_id)
    if newer_run:
        create_execution(job["id"], source="scheduler")

    [listed] = list_jobs()
    assert listed["last_status"] == expected_status
    assert listed["last_delivery_error"] == send_error
    assert get_job(job["id"])["last_status"] == "delivery_queued"
