"""A routine that needs the user's computer is held, never moved, while that computer is offline.

The gateway stays up; the Desktop app that declared the computer disconnects. On the next tick the
dependent job is refused before any worker or agent starts (``blocked_config`` with the reason and the
check recorded on the job), while a server-only job in the same store keeps running.
"""

from unittest.mock import patch

import pytest

import cron.jobs as cron_jobs
import cron.scheduler as sched
from gateway import user_device_bridge

pytestmark = pytest.mark.usefixtures("cron_owner")


class _Conn:
    """A Desktop connection as the bridge sees it: its declaration and whether it closed."""

    def __init__(self, device_id, hostname):
        self.closed = False
        self.device = {"device_id": device_id, "hostname": hostname, "mode": "ask"}


def _job(job_id, **extra):
    return {"id": job_id, "name": job_id, "prompt": "hello", "enabled": True, "state": "scheduled",
            "schedule": {"kind": "interval", "minutes": 5, "display": "every 5m"}, "deliver": "local",
            **extra}


def _tick(tmp_path, job_ids):
    ran = []

    def fake_run_job(job, **_kw):
        ran.append(job["id"])
        return True, "# ok", "ok", None

    with patch("cron.scheduler._hermes_home", tmp_path), patch("cron.scheduler.run_job", fake_run_job), \
            patch("cron.scheduler._launch_external_cron_worker", return_value=False) as launch, \
            patch("cron.scheduler_delivery._resolve_origin", return_value=None):
        for job_id in job_ids:
            fresh = next(j for j in cron_jobs.load_jobs() if j["id"] == job_id)
            assert sched.run_one_job(fresh) is True
    launched = [c.args[0]["id"] for c in launch.call_args_list]
    return ran, launched, {j["id"]: j for j in cron_jobs.load_jobs()}


def test_offline_computer_holds_dependent_job_while_server_job_runs(tmp_path):
    conn = _Conn("dev-7f3a", "studio-mac")
    user_device_bridge.declare(conn, conn.device)
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([_job("needs-mac", requires_device="studio-mac"), _job("server-only")])

        ran, _launched, jobs = _tick(tmp_path, ["needs-mac", "server-only"])
        assert ran == ["needs-mac", "server-only"]  # connected: both run
        assert jobs["needs-mac"]["device_check"]["online"] is True

        user_device_bridge.declare(conn, {**conn.device, "off_profiles": ["default"]})
        ran, _launched, jobs = _tick(tmp_path, ["needs-mac"])
        assert ran == [] and jobs["needs-mac"]["device_check"]["online"] is False  # Off for this agent

        user_device_bridge.declare(conn, conn.device)
        conn.closed = True  # Desktop disconnects; the gateway stays up
        ran, launched, jobs = _tick(tmp_path, ["needs-mac", "server-only"])

    assert ran == ["server-only"]
    assert "needs-mac" not in launched  # no worker on this host either
    held = jobs["needs-mac"]
    assert held["last_status"] == "blocked_config"
    assert "studio-mac" in held["last_error"] and "not connected" in held["last_error"]
    assert held["device_check"]["online"] is False and held["device_check"]["last_seen"]
    assert jobs["server-only"]["last_status"] == "ok"


def test_scheduler_without_a_bridge_never_runs_a_dependent_job(tmp_path):
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([_job("needs-pc", requires_device="never-connected-pc")])
        ran, launched, jobs = _tick(tmp_path, ["needs-pc"])
    assert ran == [] and launched == []
    assert jobs["needs-pc"]["last_status"] == "blocked_config"
    assert jobs["needs-pc"]["device_check"] == {
        "checked_at": jobs["needs-pc"]["device_check"]["checked_at"], "online": False, "last_seen": None}
