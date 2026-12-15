"""A failed background dispatch must not consume a manual run's claim or schedule."""
from datetime import datetime
import json
from unittest.mock import patch

import pytest

from cron import jobs
from cron.extra_fire import RESTORE_KEY, release_unstarted_manual_claim
from cron.occurrences import pending_slot_stamp


@pytest.fixture
def job_id(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr(jobs, "JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr(jobs, "OUTPUT_DIR", tmp_path / "cron" / "output")
    now = datetime.fromisoformat("2026-10-28T09:00:00-07:00")
    monkeypatch.setattr(jobs, "_hermes_now", lambda: now)
    return jobs.create_job("hi", "every 1h", name="hourly")["id"]


def _job(job_id):
    job = jobs.get_job(job_id)
    assert job is not None
    return job


def _claim(job_id):
    claimed = jobs.claim_job_for_fire(job_id, manual=True, return_job=True)
    assert isinstance(claimed, dict)
    return claimed


def _set(job_id, **fields):
    records = jobs.load_jobs()
    next(j for j in records if j["id"] == job_id).update(fields)
    jobs.save_jobs(records)


def _stamp_pending(job_id):
    now = jobs._hermes_now()
    _set(job_id, pending_slot=pending_slot_stamp(now.isoformat(), now))


@pytest.mark.parametrize("queued", [False, True])
def test_admission_failure_preserves_schedule_and_permits_immediate_retry(job_id, queued):
    from approval.context import _approval_session_key
    from tools.cronjob_tools import cronjob

    if queued:
        jobs.trigger_job(job_id)
        assert _job(job_id)[RESTORE_KEY]
    else:
        _stamp_pending(job_id)
    before = _job(job_id)
    token = _approval_session_key.set("agent:main:telegram:dm:123")
    try:
        with patch("agent.subagents.background._persist_dispatch", side_effect=OSError("private failure")) as admit, \
                patch("cron.scheduler.run_one_job") as run:
            result = json.loads(cronjob(action="run", job_id=job_id))
    finally:
        _approval_session_key.reset(token)
    admit.assert_called_once()
    run.assert_not_called()
    assert result["job"]["executed"] is False and "not started" in result["job"]["execution_skipped"]
    assert "private failure" not in str(result)
    after = _job(job_id)
    for key in ("next_run_at", "pending_slot", RESTORE_KEY, "fire_claim", "repeat", "last_run_at"):
        assert after.get(key) == before.get(key)
    assert _claim(job_id)["fire_claim"]


@pytest.mark.parametrize("change", ["replacement", "adoption", "started"])
def test_release_does_not_clear_a_claim_that_moved(job_id, change):
    claimed = _claim(job_id)
    if change == "replacement":
        _set(job_id, fire_claim={**claimed["fire_claim"], "by": "someone-else"})
    elif change == "adoption":
        from cron.fire_claim_loss import adopt_fire_claim_owner
        assert adopt_fire_claim_owner(job_id, expected_owner=claimed["fire_claim"]["by"])
    else:
        claimed["execution_id"] = "exec-1"
    held = _job(job_id)["fire_claim"]
    assert not release_unstarted_manual_claim(claimed)
    assert _job(job_id)["fire_claim"] == held


def test_release_does_not_restore_an_old_pending_slot_after_a_schedule_edit(job_id):
    _stamp_pending(job_id)
    claimed = _claim(job_id)
    assert "pending_slot" not in _job(job_id)
    jobs.update_job(job_id, {"schedule": jobs.parse_schedule("every 4h")})
    edited = _job(job_id)["next_run_at"]
    assert edited != claimed["next_run_at"]
    assert release_unstarted_manual_claim(claimed)
    after = _job(job_id)
    assert after["next_run_at"] == edited and after["fire_claim"] is None
    assert "pending_slot" not in after
