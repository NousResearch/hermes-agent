"""Removing a cron job closes its open incidents instead of leaving orphan rows forever.

A removed job never runs again, so neither ``close_incidents_for_recovered_job`` nor a later clean
send can ever fire for it. Removal via ``save_jobs(..., removed_ids=...)`` must resolve every
open incident for that job, including delivery-lane rows, whether ``remove_job`` or the
scheduler initiated the removal.
"""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from cron import incidents
import cron.jobs as cron_jobs


def _point_db(monkeypatch, tmp_path):
    monkeypatch.setattr(incidents, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    return incidents


def _job(job_id: str) -> dict:
    return {
        "id": job_id,
        "name": job_id,
        "prompt": "hello",
        "enabled": True,
        "schedule": {"kind": "interval", "minutes": 5, "display": "every 5m"},
    }


def test_remove_job_resolves_open_incidents_without_touching_other_jobs(monkeypatch, tmp_path):
    """A removed job leaves no open incident row of its own (ordinary AND delivery-lane);
    other jobs' incidents are untouched."""
    inc = _point_db(monkeypatch, tmp_path)
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([_job("doomed"), _job("keeper")])

        detected_id, _ = inc.upsert_incident("doomed", "agent crashed mid-conversation")
        alerted_id, _ = inc.upsert_incident("doomed", "provider 503")
        inc.set_incident_state(alerted_id, "alerted")
        delivery_id, _ = inc.upsert_incident(
            "doomed", "delivering result failed", failure_type=inc.DELIVERY_FAILURE_TYPE
        )
        acked_id, _ = inc.upsert_incident("doomed", "known flaky")
        inc.ack_incident(acked_id)
        keeper_id, _ = inc.upsert_incident("keeper", "provider 503")

        assert cron_jobs.remove_job("doomed") is True

        assert cron_jobs.get_job("doomed") is None
        assert cron_jobs.get_job("keeper") is not None
        # Ordinary open incidents are resolved.
        assert inc.get_incident(detected_id)["state"] == "resolved"
        assert inc.get_incident(alerted_id)["state"] == "resolved"
        assert inc.get_incident(detected_id)["closed_at"]
        assert inc.get_incident(alerted_id)["closed_at"]
        # A removed job can never make a clean send, so its delivery-lane incident must also be
        # resolved (otherwise it stays open forever).
        assert inc.get_incident(delivery_id)["state"] == "resolved"
        assert inc.get_incident(delivery_id)["closed_at"]
        # Operator-closed stays closed; other job is untouched.
        assert inc.get_incident(acked_id)["state"] == "closed"
        assert inc.get_incident(keeper_id)["state"] == "detected"


def test_remove_job_with_no_incidents_is_a_noop_success(monkeypatch, tmp_path):
    inc = _point_db(monkeypatch, tmp_path)
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([_job("clean")])

        assert cron_jobs.remove_job("clean") is True
        assert cron_jobs.get_job("clean") is None
        assert inc.count_incidents() == 0


def test_swept_expired_oneshot_resolves_incidents_via_get_due_jobs(monkeypatch, tmp_path):
    inc = _point_db(monkeypatch, tmp_path)
    with cron_jobs.use_cron_store(tmp_path):
        eight_days_ago = (cron_jobs._hermes_now() - timedelta(days=8)).isoformat()
        j = _job("oneshot-old")
        j["schedule"] = {"kind": "once", "run_at": eight_days_ago, "display": "once"}
        j["state"] = "completed"
        j["last_run_at"] = eight_days_ago
        j["next_run_at"] = eight_days_ago
        cron_jobs.save_jobs([j, _job("keeper")])
        iid, _ = inc.upsert_incident("oneshot-old", "script exit 1")

        cron_jobs.get_due_jobs()

        assert cron_jobs.get_job("oneshot-old") is None
        assert cron_jobs.get_job("keeper") is not None
        assert inc.get_incident(iid)["state"] == "resolved"
        assert inc.count_incidents() > 0


def test_removed_ids_filter_keeps_incidents_for_jobs_still_in_saved_list(monkeypatch, tmp_path):
    inc = _point_db(monkeypatch, tmp_path)
    with cron_jobs.use_cron_store(tmp_path):
        jobs = [_job("still-here"), _job("also-here")]
        cron_jobs.save_jobs(jobs)
        iid, _ = inc.upsert_incident("still-here", "script exit 1")

        cron_jobs.save_jobs(jobs, removed_ids={"still-here", "not-even-there"})

        assert inc.get_incident(iid)["state"] == "detected"


def test_save_jobs_write_failure_keeps_incidents_open(monkeypatch, tmp_path):
    inc = _point_db(monkeypatch, tmp_path)
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([_job("doomed")])
        iid, _ = inc.upsert_incident("doomed", "script exit 1")

        def _boom(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(cron_jobs, "_save_jobs_unlocked", _boom)
        with pytest.raises(OSError, match="disk full"):
            cron_jobs.save_jobs([_job("other")], removed_ids={"doomed"})

        assert inc.get_incident(iid)["state"] == "detected"


def test_ledger_close_error_does_not_fail_save_jobs(monkeypatch, tmp_path):
    inc = _point_db(monkeypatch, tmp_path)
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([_job("gone")])
        iid, _ = inc.upsert_incident("gone", "script exit 1")

        def _boom(job_id):
            raise RuntimeError("ledger unavailable")

        monkeypatch.setattr(inc, "resolve_incidents_for_removed_job", _boom)
        cron_jobs.save_jobs([], removed_ids={"gone"})

        assert cron_jobs.get_job("gone") is None
        assert inc.get_incident(iid)["state"] == "detected"


def test_consumed_or_retired_oneshot_via_save_jobs_resolves_incidents(monkeypatch, tmp_path):
    inc = _point_db(monkeypatch, tmp_path)
    with cron_jobs.use_cron_store(tmp_path):
        one_shot = _job("oneshot")
        one_shot["schedule"] = {
            "kind": "once", "run_at": cron_jobs._hermes_now().isoformat(), "display": "once"
        }
        cron_jobs.save_jobs([one_shot])
        alerted_id, _ = inc.upsert_incident("oneshot", "script exit 1")
        inc.set_incident_state(alerted_id, "alerted")
        delivery_id, _ = inc.upsert_incident(
            "oneshot", "delivering result failed", failure_type=inc.DELIVERY_FAILURE_TYPE
        )

        cron_jobs.save_jobs([_job("other")], removed_ids={"oneshot"})

        assert cron_jobs.get_job("oneshot") is None
        assert inc.get_incident(alerted_id)["state"] == "resolved"
        assert inc.get_incident(delivery_id)["state"] == "resolved"
