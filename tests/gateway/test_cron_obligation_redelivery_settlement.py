"""A cron text the platform refused, then took from the delivery ledger, is booked delivered (#175701)."""

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from gateway import delivery_ledger as dl
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.run import GatewayRunner
from persistence_assembly import profile_scope


class _Adapter:
    """Refuses every send while ``down``; the chat ``refused`` never takes one."""

    platform = Platform.TELEGRAM
    _owner_profile = None
    down = True

    async def send(self, chat_id, content, metadata=None, **_kw):
        if chat_id == "refused":
            return SendResult(success=False, error="chat not found", retryable=False)
        if self.down:
            return SendResult(success=False, error="send_path_degraded", retryable=True)
        return SendResult(success=True, message_id="1")


@pytest.fixture
def cron(tmp_path, monkeypatch):
    """The real run bookkeeping, queue drain, ledger and replay around that adapter."""
    from cron import delivery_queue, executions, incidents, jobs, scheduler
    from gateway.outbound import send as outbound

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=tmp_path))
    monkeypatch.setattr(dl, "ledger_enabled", lambda config=None: True)
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda: SimpleNamespace(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="t")}, get_home_channel=lambda p: None))

    async def standalone(*_a, **_kw):
        return {"error": "cannot connect to host", "retryable": True}

    monkeypatch.setattr(outbound, "_send_pinned_to_platform", standalone)
    adapter = _Adapter()
    runner = object.__new__(GatewayRunner)
    runner.adapters, runner._profile_adapters, runner.session_store = {Platform.TELEGRAM: adapter}, {}, None
    runner._active_profile_name = lambda: "default"
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()

    def run_job(job, text):
        run = executions.create_execution(job["id"], source="builtin")["id"]
        delivery_queue.enqueue(run, dict(job, execution_id=run), text)
        jobs.mark_job_run(job["id"], True, status="delivery_queued", execution_id=run)
        executions.finish_execution(run, success=True, delivery_outcome="queued")
        scheduler.drain_delivery_queue(runner.adapters, loop)
        return run

    def replay():
        claimed = dl.sweep_failed_for_runtime("telegram", now=time.time() + 3600)
        assert claimed
        asyncio.run_coroutine_threadsafe(runner._redeliver_claimed_obligations(claimed), loop).result(60)

    def books(job, run):
        saved = jobs.get_job(job["id"])
        incident = next(row for row in incidents.list_incidents() if row["job_id"] == job["id"])
        return (saved["last_status"], bool(saved["last_delivery_error"]), executions.get_execution(run)["delivery_outcome"],
                delivery_queue.get_status(run)["status"], incident["state"] == "resolved")

    yield SimpleNamespace(create=jobs.create_job, adapter=adapter, run_job=run_job, replay=replay, books=books)
    loop.call_soon_threadsafe(loop.stop)


FAILED = ("delivery_failed", True, "failed", "failed", False)
DELIVERED = ("ok", False, "delivered", "delivered", True)


def test_a_run_is_delivered_once_its_queued_text_arrives(cron):
    job = cron.create(prompt="p", schedule="every 1h", deliver="telegram:1")
    run = cron.run_job(job, "the report")
    assert cron.books(job, run) == FAILED
    cron.replay()  # still down
    assert cron.books(job, run) == FAILED
    cron.adapter.down = False
    cron.replay()
    assert cron.books(job, run) == DELIVERED


def test_an_arrived_text_clears_no_other_failure(cron):
    partial = cron.create(prompt="p", schedule="every 1h", deliver="telegram:1,telegram:refused")
    partial_run = cron.run_job(partial, "for two chats")
    job = cron.create(prompt="p", schedule="every 1h", deliver="telegram:2")
    first = cron.run_job(job, "monday")
    refused = cron.run_job(dict(job, deliver="telegram:refused"), "tuesday")
    cron.adapter.down = False
    cron.replay()
    assert cron.books(partial, partial_run) == FAILED  # one chat never got it
    assert cron.books(job, refused) == FAILED
    assert cron.books(job, first)[2:4] == ("delivered", "delivered")  # the run whose text arrived
