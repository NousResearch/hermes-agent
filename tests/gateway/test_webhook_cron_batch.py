"""``batch`` on a ``cron_job`` webhook route: distinct events queue for ONE run of the job.

Invariants: every distinct event reaches that run (a provider retry does not add a second copy), the
pending count is readable, and a manual flush racing the quiet-window timer starts exactly one run
while events that arrive during it stay queued for the next one.
"""

import asyncio
import json
import threading
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.webhook import _INSECURE_NO_AUTH, WebhookAdapter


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
