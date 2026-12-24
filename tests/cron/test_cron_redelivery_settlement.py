"""A cron run booked delivery_failed is settled once the gateway ledger redelivers its obligation.

The live-adapter rejection lane (``cron.scheduler_delivery_standalone._queue_for_live_reconnect``)
books the run as NOT DELIVERED (job record, executions row, deliveries.db row, delivery incident)
and hands the payload to the gateway delivery ledger. A later successful redelivery proves the
user received the text, so the cron books must say delivered instead of leaving the job
``delivery_failed`` forever (#175701).
"""
from cron import delivery_outcome, delivery_queue, executions, incidents, jobs

LIVE_ERROR = (
    "live adapter delivery to discord:123 failed: send_path_degraded; queued text for "
    "discord:123 for redelivery once the live adapter reconnects"
)


def _failed_run(tmp_path, monkeypatch):
    """A run the live-adapter rejection lane booked delivery_failed, with an alerted incident."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="discord:123")
    run = executions.create_execution(job["id"], source="builtin")
    executions.finish_execution(run["id"], success=True, delivery_outcome="failed")
    jobs.mark_job_run(job["id"], True, delivery_error=LIVE_ERROR, execution_id=run["id"])
    delivery_queue.enqueue(run["id"], job, "the report")
    assert delivery_queue.drain(lambda queued_job, content, for_failure: "live adapter send failed") == 1
    incident = next(row for row in incidents.list_incidents() if row["job_id"] == job["id"])
    incidents.set_incident_state(incident["id"], "alerted")
    return job["id"], run["id"], incident["id"]


def test_redelivered_obligation_settles_the_failed_run(tmp_path, monkeypatch):
    job_id, execution_id, incident_id = _failed_run(tmp_path, monkeypatch)
    assert delivery_queue.get_status(execution_id)["status"] == "failed"
    assert executions.get_execution(execution_id)["delivery_outcome"] == "failed"
    assert jobs.get_job(job_id)["last_status"] == "delivery_failed"

    assert delivery_outcome.settle_redelivered_obligation(job_id, execution_id) is True

    row = delivery_queue.get_status(execution_id)
    assert (row["status"], row["error"]) == ("delivered", None)
    assert executions.get_execution(execution_id)["delivery_outcome"] == "delivered"
    saved = jobs.get_job(job_id)
    assert (saved["last_status"], saved["last_delivery_error"]) == ("ok", None)
    assert incidents.get_incident(incident_id)["state"] == "resolved"


def test_a_later_run_keeps_its_own_delivery_status(tmp_path, monkeypatch):
    job_id, execution_id, incident_id = _failed_run(tmp_path, monkeypatch)
    later = executions.create_execution(job_id, source="builtin")
    executions.finish_execution(later["id"], success=True, delivery_outcome="failed")
    jobs.mark_job_run(job_id, True, delivery_error="a later refusal", execution_id=later["id"])

    delivery_outcome.settle_redelivered_obligation(job_id, execution_id)

    saved = jobs.get_job(job_id)
    assert (saved["last_status"], saved["last_delivery_error"]) == (
        "delivery_failed", "a later refusal")
    assert incidents.get_incident(incident_id)["state"] == "alerted"
    # The redelivered run's own books still close.
    assert delivery_queue.get_status(execution_id)["status"] == "delivered"
    assert executions.get_execution(execution_id)["delivery_outcome"] == "delivered"


def test_a_pruned_failed_row_settles_through_its_tombstone(tmp_path, monkeypatch):
    job_id, execution_id, _incident_id = _failed_run(tmp_path, monkeypatch)
    monkeypatch.setattr(delivery_queue, "MAX_TERMINAL_DELIVERIES", 0)
    with delivery_queue._transaction() as conn:
        delivery_queue._prune_terminal_unlocked(conn)
    assert delivery_queue.get_status(execution_id)["status"] == "failed"  # the tombstone's copy

    delivery_outcome.settle_redelivered_obligation(job_id, execution_id)

    assert delivery_queue.get_status(execution_id)["status"] == "delivered"
    assert jobs.get_job(job_id)["last_status"] == "ok"


def test_settling_twice_is_a_no_op(tmp_path, monkeypatch):
    job_id, execution_id, _incident_id = _failed_run(tmp_path, monkeypatch)
    assert delivery_outcome.settle_redelivered_obligation(job_id, execution_id) is True
    first = jobs.get_job(job_id)

    assert delivery_outcome.settle_redelivered_obligation(job_id, execution_id) is False

    assert jobs.get_job(job_id) == first
    assert delivery_queue.get_status(execution_id)["status"] == "delivered"
