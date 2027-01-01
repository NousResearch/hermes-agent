"""Removing a cron job closes its open incidents instead of leaving orphan rows forever.

A removed job never runs again, so neither ``close_incidents_for_recovered_job`` nor a later clean
send can ever fire for it. ``remove_job`` must resolve every open incident row for that job
(including delivery-lane rows) so the operator's incident list does not carry rows that can never
resolve.
"""

from __future__ import annotations

import sys
from pathlib import Path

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
