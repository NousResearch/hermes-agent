"""One unreadable queued job must not stop the other cron deliveries. Regression for #174199."""

from __future__ import annotations

import pytest

from cron import delivery_queue, executions, jobs, scheduler


@pytest.fixture
def queued_run(tmp_path, monkeypatch):
    """A real run whose output is queued, followed by a healthy delivery behind it."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(delivery_queue, "_ACTIVE_DELIVERIES", set())
    monkeypatch.setattr(scheduler, "run_job", lambda job, **kw: (True, "raw", "the result", None))
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="telegram:fixture")
    scheduler.run_one_job(job)
    execution = executions.latest_execution(job["id"])
    assert execution is not None
    delivery_queue.enqueue("healthy", {"id": "other"}, "brief")
    return job["id"], execution["id"]


def _corrupt(execution_id, job_json):
    with delivery_queue._transaction() as conn:
        conn.execute("UPDATE deliveries SET job_json=? WHERE execution_id=?", (job_json, execution_id))


def _drain():
    sent = []
    delivery_queue.drain(lambda job, content, for_failure: sent.append((job, content)))
    return sent


def _assert_settled(job_id, execution_id, error):
    saved = jobs.get_job(job_id)
    assert saved is not None
    assert saved["last_status"] == "delivery_failed"
    assert error in saved["last_delivery_error"]
    execution = executions.get_execution(execution_id)
    assert execution is not None and execution["delivery_outcome"] == "failed"


def test_abandoned_unreadable_delivery_is_fenced_and_the_rest_are_sent(queued_run, monkeypatch):
    job_id, execution_id = queued_run
    assert delivery_queue.claim_next()["execution_id"] == execution_id
    _corrupt(execution_id, "{bad")
    monkeypatch.setattr(delivery_queue, "_PROCESS_ID", "replacement-gateway")
    monkeypatch.setattr(delivery_queue, "_owner_is_live", lambda _pid, _started: False)

    assert _drain() == [({"id": "other"}, "brief")]
    assert delivery_queue.get_status(execution_id)["status"] == "unknown"
    assert delivery_queue.get_status("healthy")["status"] == "delivered"
    _assert_settled(job_id, execution_id, "outcome is unknown")


@pytest.mark.parametrize("job_json", ["{bad", "[]"])
def test_pending_unreadable_delivery_fails_unsent_and_the_rest_are_sent(queued_run, job_json):
    job_id, execution_id = queued_run
    _corrupt(execution_id, job_json)

    assert _drain() == [({"id": "other"}, "brief")]
    assert delivery_queue.get_status(execution_id)["status"] == "failed"
    assert delivery_queue.get_status("healthy")["status"] == "delivered"
    _assert_settled(job_id, execution_id, "nothing was sent")
