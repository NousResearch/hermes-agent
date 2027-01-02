"""The canonical delivery queue row is the cron run's send: it obeys the same fire-claim fence,
receipt and settlement rules as a direct send."""
import pytest

from cron import delivery_outcome, delivery_queue, executions, jobs, scheduler
from hermes_cli.cron import cron_runs


def test_claim_stolen_after_the_ownership_sample_queues_no_ghost_send(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(scheduler, "run_job", lambda job, **kw: (True, "raw", "the result", None))
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="telegram:fixture")
    fire = jobs.claim_job_for_fire(job["id"], return_job=True, force=True)
    samples = []
    real_lost = scheduler._FireOwnership.lost

    def stolen_after_second_sample(self):
        verdict = real_lost(self)
        samples.append(verdict)
        if len(samples) == 2:  # _save_compose_deliver's pre-send sample: a replacement wins now
            jobs.update_job(job["id"], {"fire_claim": dict(fire["fire_claim"], by="replacement")})
        return verdict

    monkeypatch.setattr(scheduler._FireOwnership, "lost", stolen_after_second_sample)
    scheduler.run_one_job(fire)
    execution = executions.latest_execution(job["id"])
    assert samples[:2] == [False, False]
    assert delivery_queue.get_status(execution["id"]) is None
    assert execution["status"] == "failed"


@pytest.mark.parametrize("keep", [0, 1000])
def test_dead_drain_owner_settles_the_run_it_fenced_unknown(tmp_path, monkeypatch, capsys, keep):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(delivery_queue, "MAX_TERMINAL_DELIVERIES", keep)
    monkeypatch.setattr(scheduler, "run_job", lambda job, **kw: (True, "raw", "the result", None))
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="telegram:fixture", context_from="self")
    scheduler.run_one_job(job)
    execution = executions.latest_execution(job["id"])
    assert execution is not None
    assert jobs.get_job(job["id"])["last_status"] == "delivery_queued"
    claimed = delivery_queue.claim_next()
    delivery_queue._ACTIVE_DELIVERIES.discard(claimed["execution_id"])
    with delivery_queue._transaction() as conn:  # the claiming gateway died mid-send
        conn.execute("UPDATE deliveries SET owner_process_id='gone', owner_pid=999999 "
                     "WHERE execution_id=?", (execution["id"],))
    sent = []
    delivery_queue.drain(lambda *args: sent.append(args))
    saved = jobs.get_job(job["id"])
    assert saved is not None
    assert sent == [], "an uncertain send is never retried"
    assert saved["last_status"] == "delivery_failed" and "unknown" in saved["last_delivery_error"]
    assert executions.get_execution(execution["id"])["delivery_outcome"] == "failed"

    prompt = scheduler._build_job_prompt(saved)
    assert prompt is not None
    assert "Delivery of that output is unknown" in prompt
    assert "platform refused" not in prompt and "has not seen it" not in prompt
    refused = executions.create_execution(job["id"], source="builtin")
    executions.finish_execution(refused["id"], success=True, delivery_outcome="failed")
    cron_runs(job["id"])
    lines = capsys.readouterr().out.splitlines()
    assert "unknown" in next(line for line in lines if line.startswith(execution["id"]))
    assert "NOT delivered" in next(line for line in lines if line.startswith(refused["id"]))


def test_unreadable_queue_leaves_a_refusal_unverified_not_unknown(tmp_path, monkeypatch, capsys, caplog):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="telegram:fixture", context_from="self")
    refused = executions.create_execution(job["id"], source="builtin")
    executions.finish_execution(refused["id"], success=True, delivery_outcome="failed")
    delivery_queue.queue_path().mkdir(parents=True)  # exists, but no database opens there
    saved = jobs.get_job(job["id"])
    assert saved is not None

    note = delivery_outcome.previous_output_delivery_note(saved)
    cron_runs(job["id"])

    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith(refused["id"]))
    assert "unknown" not in line and "may have arrived" not in line
    assert "queue unreadable" in line
    assert "may already have reached" not in note and "Do not resend" not in note
    assert "could not be read" in note
    warnings = [r for r in caplog.records if r.levelname == "WARNING" and r.name == delivery_outcome.__name__]
    assert warnings and str(delivery_queue.queue_path()) in warnings[0].getMessage()


def test_origin_with_no_resolvable_target_is_not_configured_never_delivered(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(scheduler, "run_job", lambda job, **kw: (True, "raw", "the result", None))
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="origin")
    scheduler.run_one_job(job)
    execution = executions.latest_execution(job["id"])
    assert delivery_queue.get_status(execution["id"]) is None, "no target: nothing is queued"
    assert execution["delivery_outcome"] == "not_configured"
    assert jobs.get_job(job["id"])["last_status"] == "ok"
