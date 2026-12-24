"""A redelivered cron obligation settles the cron run that booked delivery_failed (#175701).

The live-adapter rejection lane records the obligation (carrying the run's job and execution ids
in its routing metadata) and books the run NOT DELIVERED. When the gateway ledger later
redelivers the obligation successfully, the cron books (queue row, execution ledger, job record,
incident) must follow the delivered outcome.
"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway import delivery_ledger as dl
from gateway.config import Platform
from gateway.run import GatewayRunner
from persistence_assembly import profile_scope


@pytest.fixture(autouse=True)
def _fresh_ledger(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=home))
    monkeypatch.setattr(dl, "ledger_enabled", lambda config=None: True)


def _record(oid="ob-1", session_key="cron:discord:123", **kw):
    dl.record_obligation(
        obligation_id=oid, session_key=session_key, platform=kw.get("platform", "discord"),
        chat_id=kw.get("chat_id", "123"), thread_id=kw.get("thread_id"),
        content=kw.get("content", "the report"),
        **({"routing_metadata": kw["routing_metadata"]} if "routing_metadata" in kw else {}),
    )


def _adapter():
    adapter = MagicMock()
    adapter.platform = Platform.DISCORD
    adapter.send = AsyncMock(return_value=MagicMock(success=True, error=""))
    return adapter


def _runner(adapter):
    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.DISCORD: adapter}
    runner._profile_adapters = {}
    runner._active_profile_name = lambda: "default"
    runner.session_store = None
    return runner


def _failed_run(tmp_path, monkeypatch):
    """A run booked delivery_failed by the live-reject lane, with its incident alerted."""
    from cron import delivery_queue, executions, incidents, jobs

    cron_home = tmp_path / "cron-home"
    cron_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(cron_home))
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="discord:123")
    run = executions.create_execution(job["id"], source="builtin")
    executions.finish_execution(run["id"], success=True, delivery_outcome="failed")
    jobs.mark_job_run(job["id"], True, delivery_error=(
        "live adapter delivery to discord:123 failed: send_path_degraded; queued text for "
        "discord:123 for redelivery once the live adapter reconnects"), execution_id=run["id"])
    delivery_queue.enqueue(run["id"], job, "the report")
    assert delivery_queue.drain(
        lambda queued_job, content, for_failure: "live adapter send failed") == 1
    incident = next(row for row in incidents.list_incidents() if row["job_id"] == job["id"])
    incidents.set_incident_state(incident["id"], "alerted")
    return job["id"], run["id"], incident["id"]


class TestCronLinkInRoutingSnapshot:
    def test_the_snapshot_keeps_the_cron_run_link(self):
        _record(routing_metadata={"profile": "default", "cron_job_id": "job-1",
                                  "cron_execution_id": "exec-1", "authorization": "secret"})
        dl.mark_failed("ob-1", "send_path_degraded")

        claimed = dl.sweep_failed_for_runtime("discord")

        assert claimed[0]["routing_metadata"] == {
            "profile": "default", "cron_job_id": "job-1", "cron_execution_id": "exec-1"}


class TestRedeliveredCronObligation:
    @pytest.mark.asyncio
    async def test_a_redelivered_cron_obligation_settles_the_failed_run(self, tmp_path, monkeypatch):
        from cron import delivery_queue, executions, incidents, jobs

        job_id, execution_id, incident_id = _failed_run(tmp_path, monkeypatch)
        _record(routing_metadata={"profile": "default", "cron_job_id": job_id,
                                  "cron_execution_id": execution_id})
        dl.mark_failed("ob-1", "send_path_degraded")

        claimed = dl.sweep_failed_for_runtime("discord")
        assert await _runner(_adapter())._redeliver_claimed_obligations(claimed) == 1

        saved = jobs.get_job(job_id)
        assert (saved["last_status"], saved["last_delivery_error"]) == ("ok", None)
        assert executions.get_execution(execution_id)["delivery_outcome"] == "delivered"
        assert delivery_queue.get_status(execution_id)["status"] == "delivered"
        assert incidents.get_incident(incident_id)["state"] == "resolved"

    @pytest.mark.asyncio
    async def test_a_failed_redelivery_leaves_the_run_delivery_failed(self, tmp_path, monkeypatch):
        from cron import delivery_queue, executions, jobs

        job_id, execution_id, _incident_id = _failed_run(tmp_path, monkeypatch)
        _record(routing_metadata={"profile": "default", "cron_job_id": job_id,
                                  "cron_execution_id": execution_id})
        dl.mark_failed("ob-1", "send_path_degraded")
        adapter = _adapter()
        adapter.send = AsyncMock(return_value=MagicMock(success=False, error="still down"))

        claimed = dl.sweep_failed_for_runtime("discord")
        assert await _runner(adapter)._redeliver_claimed_obligations(claimed) == 0

        assert jobs.get_job(job_id)["last_status"] == "delivery_failed"
        assert executions.get_execution(execution_id)["delivery_outcome"] == "failed"
        assert delivery_queue.get_status(execution_id)["status"] == "failed"
