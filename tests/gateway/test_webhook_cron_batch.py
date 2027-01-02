"""``batch`` on a ``cron_job`` webhook route: distinct events queue for ONE run of the job.

Invariants: every distinct event reaches that run (a provider retry does not add a second copy), the
pending count is readable, and a manual flush racing the quiet-window timer starts exactly one run
while events that arrive during it stay queued for the next one.
"""

import asyncio
import json
import threading
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.webhook import _INSECURE_NO_AUTH, WebhookAdapter
from tests.waiting import async_wait_until


def _client(batch):
    route = {"secret": _INSECURE_NO_AUTH, "cron_job": "triage", "prompt": "ticket {id}: {title}"}
    if batch is not None:
        route["batch"] = batch
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": 0,
                                                                  "routes": {"tickets": route}}))
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    app.router.add_post("/webhooks/{route_name}/batch", adapter._handle_batch_control)
    return adapter, TestClient(TestServer(app))


async def _post(cli, delivery, n):
    body = json.dumps({"id": n, "title": f"issue {n}"}).encode()
    resp = await cli.post("/webhooks/tickets", data=body, headers={
        "Content-Type": "application/json", "X-GitHub-Delivery": delivery, "X-GitHub-Event": "issues"})
    return resp.status, await resp.json()


async def _settle(adapter):
    for _ in range(50):
        await asyncio.sleep(0.02)
        tasks = [t for t in (*adapter._background_tasks, *adapter._batcher._running.values()) if not t.done()]
        if not tasks and not adapter._batcher._pending:
            return


@pytest.mark.asyncio
async def test_three_events_and_a_retry_reach_one_run_as_three_entries():
    adapter, cli = _client({"window_seconds": 30})
    fired = []

    def _execute(job_ref, extra_prompt=None):
        fired.append(extra_prompt)
        return {"claimed": True, "success": True, "error": None}

    with patch("tools.cronjob_tools.execute_job_for_event", side_effect=_execute):
        async with cli:
            replies = [await _post(cli, "d-1", 1), await _post(cli, "d-2", 2), await _post(cli, "d-2", 2),
                       await _post(cli, "d-3", 3)]
            status = await (await cli.post("/webhooks/tickets/batch", json={"action": "status"})).json()
            flushed = await (await cli.post("/webhooks/tickets/batch", json={"action": "flush"})).json()
            await _settle(adapter)

    assert [r[1].get("pending") for r in replies] == [1, 2, None, 3]
    assert replies[2][1]["status"] == "duplicate"
    assert status["pending"] == 3 and status["delivery_ids"] == ["d-1", "d-2", "d-3"]
    assert flushed["flushed"] == 3 and flushed["started"] is True
    assert len(fired) == 1
    assert [fired[0].count(f"ticket {n}: issue {n}") for n in (1, 2, 3)] == [1, 1, 1]


@pytest.mark.asyncio
async def test_flush_racing_the_timer_starts_one_run_and_later_arrivals_wait():
    adapter, cli = _client({"window_seconds": 0.3})
    fired, release = [], threading.Event()

    def _execute(job_ref, extra_prompt=None):
        fired.append(extra_prompt)
        release.wait(5)
        return {"claimed": True, "success": True, "error": None}

    with patch("tools.cronjob_tools.execute_job_for_event", side_effect=_execute):
        async with cli:
            await _post(cli, "d-1", 1)
            await _post(cli, "d-2", 2)
            await cli.post("/webhooks/tickets/batch", json={"action": "flush"})
            await asyncio.sleep(0.4)  # health: allow HX013 -- the window timer firing after the flush is the race
            _, late = await _post(cli, "d-3", 3)
            await asyncio.sleep(0.6)  # health: allow HX013 -- late event's window ends while the first run is busy
            runs_while_busy = len(fired)
            pending_while_busy = adapter._batcher.status(("", "triage"))["pending"]
            release.set()
            await _settle(adapter)

    assert runs_while_busy == 1 and late["pending"] == 1 and pending_while_busy == 1
    assert len(fired) == 2
    assert "issue 1" in fired[0] and "issue 2" in fired[0] and "issue 3" not in fired[0]
    assert "issue 3" in fired[1] and "issue 1" not in fired[1]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -1, 0, True])
def test_validate_batch_config_rejects_nonfinite_and_bool(bad):
    from gateway.platforms.webhook_batch import validate_batch_config
    from hermes_cli.webhook import _route_batch
    from types import SimpleNamespace

    with pytest.raises(ValueError):
        validate_batch_config("tickets", {"cron_job": "triage", "batch": {"window_seconds": bad}})
    with pytest.raises(ValueError):
        validate_batch_config("tickets", {"cron_job": "triage", "batch": {"max_wait_seconds": bad}})
    if not isinstance(bad, bool):
        _, err = _route_batch(SimpleNamespace(cron_job="triage", batch_window=bad, batch_max=None))
        assert err is not None


@pytest.mark.asyncio
async def test_null_batch_fields_and_cross_route_same_delivery_id_both_accepted():
    from gateway.platforms.webhook_batch import CronEventBatcher, QueuedEvent

    started = []

    async def _run(key, events):
        started.append(events)

    batcher = CronEventBatcher(_run, clock=lambda: 0.0)
    settings = {"window_seconds": None, "max_wait_seconds": None, "max_events": None}
    s1 = batcher.add(("", "triage"), QueuedEvent("dup-1", "route-a", "issues", "from A"), settings)
    s2 = batcher.add(("", "triage"), QueuedEvent("dup-1", "route-b", "issues", "from B"), settings)
    assert s1["queued"] is True and s2["queued"] is True
    assert s2["pending"] == 2
    batcher.flush(("", "triage"))
    await asyncio.sleep(0)
    assert len(started) == 1 and len(started[0]) == 2


@pytest.mark.asyncio
async def test_disconnect_closes_runner_immediately_without_waiting_on_long_running_batch():
    adapter, cli = _client({"window_seconds": 30})
    release = threading.Event()
    cleaned = []

    class _FakeRunner:
        async def cleanup(self):
            cleaned.append(True)

    def _execute(job_ref, extra_prompt=None):
        release.wait(10)
        return {"claimed": True, "success": True, "error": None}

    adapter._runner = _FakeRunner()
    with patch("tools.cronjob_tools.execute_job_for_event", side_effect=_execute):
        async with cli:
            await _post(cli, "d-1", 1)
            await cli.post("/webhooks/tickets/batch", json={"action": "flush"})
            await asyncio.wait_for(adapter.disconnect(), timeout=1.0)
    release.set()
    await _settle(adapter)
    assert cleaned == [True]
    assert adapter._runner is None


@pytest.mark.asyncio
async def test_a_restart_hands_interrupted_and_waiting_events_to_one_new_run(tmp_path, monkeypatch):
    """The shutdown kills the run, which still returns ``claimed`` while the loop is alive: that must
    not count as handled. A second cut-off run ends it, so an event cannot restart the gateway forever."""
    from gateway.platforms import webhook_batch, webhook_batch_store as store

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(webhook_batch, "_GATEWAY_POLL_SECONDS", 0.01)
    runs: list[str] = []
    entered, killed = threading.Event(), threading.Event()

    def execute(_job_ref, extra_prompt=None):
        runs.append(extra_prompt)
        entered.set()
        killed.wait(5)
        return {"claimed": True, "success": False, "error": "interrupted"}

    def saved():
        return sorted(json.loads(p.read_text(encoding="utf-8"))["delivery_id"] for p in (tmp_path / store.DIRNAME).glob("*.json"))

    async def stop(adapter):
        assert await asyncio.to_thread(entered.wait, 5)
        adapter.gateway_runner = SimpleNamespace(_draining=True, _running=True)
        killed_runs = list(adapter._batcher._running.values())
        killed.set()
        await asyncio.wait_for(asyncio.gather(*killed_runs), 5)
        for task in list(adapter._batcher._running.values()):
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        store._owned.clear()  # the process is gone
        entered.clear()
        killed.clear()

    with patch("tools.cronjob_tools.execute_job_for_event", side_effect=execute):
        first, cli = _client({"max_events": 1})
        async with cli:
            for n in (1, 2):
                assert (await _post(cli, f"d-{n}", n))[0] == 202
            await stop(first)
        assert len(runs) == 1 and len(saved()) == 2

        second, _ = _client({"max_events": 1})
        recovery = asyncio.create_task(webhook_batch.recover_cron_batches(second))
        await stop(second)
        recovery.cancel()  # as disconnect() does
        await asyncio.gather(recovery, return_exceptions=True)
        assert len(runs) == 2
        assert "issue 1" in runs[1] and "issue 2" in runs[1] and "interrupted an earlier run" in runs[1]

        third, _ = _client({"max_events": 1})
        killed.set()
        await webhook_batch.recover_cron_batches(third)
        await _settle(third)
    assert len(runs) == 3 and "issue 1" not in runs[2] and "issue 2" in runs[2]
    assert saved() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("held_by", ["pause", "schedule", "other run"])
async def test_recovered_events_wait_for_a_job_that_cannot_start_yet(tmp_path, monkeypatch, caplog, held_by):
    """The sender got its 202 and will not send again, so a job that refuses them must not delete them."""
    from cron import scheduler
    from cron.jobs import claim_job_for_fire, create_job, mark_job_run, pause_job, resume_job
    from gateway.platforms import webhook_batch, webhook_batch_store as store

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for name, value in {"_GATEWAY_POLL_SECONDS": 0.01, "_RETRY_SECONDS": 0.01, "_CRON_SETTLE_SECONDS": 0.05}.items():
        monkeypatch.setattr(webhook_batch, name, value, raising=False)
    job = create_job(prompt="triage", schedule="every 1h", name="triage")
    runs = []
    owner = object()

    def run(claimed, *, extra_prompt=None, **_kw):
        runs.append(extra_prompt)
        mark_job_run(claimed["id"], True)
        return True

    monkeypatch.setattr(scheduler, "run_one_job", run)
    if held_by == "pause":
        pause_job(job["id"], reason="run of the last gateway not settled")
        unsettled = tmp_path / "cron" / "admissions" / "a.json"
        unsettled.parent.mkdir(parents=True, exist_ok=True)
        unsettled.write_text("{}")
        free = lambda: resume_job(job["id"])
    elif held_by == "schedule":
        assert claim_job_for_fire(job["id"], manual=True)
        free = lambda: mark_job_run(job["id"], True)
    else:
        assert scheduler.try_register_running_job(job["id"], owner=owner, future=Future())
        free = lambda: (scheduler.release_running_job(job["id"], owner=owner), mark_job_run(job["id"], True))
    store.save(tmp_path, ("", "triage"), [webhook_batch.QueuedEvent("d-1", "tickets", "issues", "ticket 1")])
    store._owned.clear()
    saved = lambda: [json.loads(p.read_text())["runs"] for p in (tmp_path / store.DIRNAME).glob("*.json")]

    adapter, _ = _client({"max_events": 1})
    recovery = asyncio.create_task(webhook_batch.recover_cron_batches(adapter))
    await async_wait_until(lambda: "wait for a paused job" in caplog.text or "could not start yet" in caplog.text
                           or not saved(), timeout=10)
    assert len(saved()) == 1 and runs == []
    free()
    await asyncio.wait_for(recovery, 20)
    await _settle(adapter)
    assert len(runs) == 1 and "ticket 1" in runs[0] and "interrupted" not in runs[0] and saved() == []


@pytest.mark.asyncio
async def test_a_run_cut_off_late_in_the_stop_keeps_its_events(tmp_path, monkeypatch):
    """The stop clears ``_draining`` before the last killed run has returned; the gateway is still going down."""
    from gateway.platforms import webhook_batch_store as store

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter, cli = _client({"max_events": 1})

    def execute(_job_ref, extra_prompt=None):
        adapter.gateway_runner = SimpleNamespace(_draining=False, _running=False, _stop_task=object())
        return {"claimed": True, "success": False, "error": "interrupted"}

    with patch("tools.cronjob_tools.execute_job_for_event", side_effect=execute):
        async with cli:
            await _post(cli, "d-1", 1)
            await _settle(adapter)
    assert len(list((tmp_path / store.DIRNAME).glob("*.json"))) == 1
