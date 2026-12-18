"""A webhook ``cron_job`` receipt leads its owner to the exact run it started, and only its owner.

Covers: a delivery that hits a paused job is filed ``blocked`` (never a success or a plain failure);
an accepted delivery names the execution-ledger attempt its run used, reads back that run's state
from the owning profile only, and no lookup returns the event payload.
"""

import asyncio
import json
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter, _INSECURE_NO_AUTH
from gateway.platforms.webhooks.receipts import read_profile_history
from hermes_constants import get_hermes_home


def _client(job_ref: str) -> tuple[TestClient, WebhookAdapter]:
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={
        "host": "127.0.0.1", "port": 0,
        "routes": {"deploys": {"secret": _INSECURE_NO_AUTH, "cron_job": job_ref, "prompt": "deploy {note}"}}}))
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    return TestClient(TestServer(app)), adapter


async def _post(cli: TestClient, delivery_id: str, note: str):
    resp = await cli.post("/webhooks/deploys", data=json.dumps({"note": note}).encode(),
                          headers={"Content-Type": "application/json", "X-GitHub-Delivery": delivery_id})
    return resp.status, await resp.json()


@pytest.mark.asyncio
async def test_paused_job_is_filed_blocked_not_success_or_failure():
    from cron.jobs import create_job

    job = create_job(prompt="ship it", schedule="every 5m", name="deployer", paused=True)
    cli, adapter = _client(job["id"])
    async with cli:
        status, body = await _post(cli, "d-paused", "v1")
    await asyncio.gather(*adapter._background_tasks, return_exceptions=True)

    assert status == 503 and body.get("status") != "accepted"
    row, = read_profile_history(get_hermes_home(), delivery_id="d-paused")
    assert row["outcome"] == "blocked"
    assert row["run"] is None and row["execution_id"] is None


@pytest.mark.asyncio
async def test_accepted_delivery_maps_to_its_exact_run_for_its_profile_only(monkeypatch):
    from cron.executions import finish_execution, get_execution, mark_execution_running
    from cron.jobs import create_job

    job = create_job(prompt="ship it", schedule="every 5m", name="deployer")
    ran = []

    def _run(claimed_job, extra_prompt=None):  # stands in for the agent run: settles its own attempt
        ran.append(claimed_job.get("execution_id"))
        mark_execution_running(claimed_job["execution_id"])
        finish_execution(claimed_job["execution_id"], success=True)
        return {"claimed": True, "success": True, "error": None}

    cli, adapter = _client(job["id"])
    with patch("tools.cronjob_tools._run_claimed_job", side_effect=_run):
        async with cli:
            status, body = await _post(cli, "d-ok", "PAYLOAD_TEXT_never_in_status")
            await asyncio.gather(*adapter._cron_deliveries, return_exceptions=True)
    await asyncio.gather(*adapter._background_tasks, return_exceptions=True)

    assert status == 202 and body["status_url"] == "/api/webhooks/deliveries/d-ok"
    execution_id, = ran
    assert execution_id and (get_execution(execution_id) or {}).get("source") == "webhook"
    row, = read_profile_history(get_hermes_home(), delivery_id="d-ok")
    assert row["outcome"] == "accepted" and row["execution_id"] == execution_id
    assert row["run"]["id"] == execution_id and row["run"]["status"] == "completed"
    assert row["run"]["job_id"] == job["id"]
    assert "PAYLOAD_TEXT" not in json.dumps(row)

    other = get_hermes_home() / "profiles" / "other"
    other.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(other))
    assert read_profile_history(other, delivery_id="d-ok") == []
