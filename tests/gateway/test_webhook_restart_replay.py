"""A signed delivery replayed after the webhook server restarts must not run a routine twice."""
import asyncio
import hashlib
import hmac
import json
import os
import threading
import time
from pathlib import Path

import aiohttp
import pytest

from gateway.config import PlatformConfig
from gateway.platforms import webhook_replay
from gateway.platforms.base import SendResult
from gateway.platforms.webhook import WebhookAdapter, _WebhookDeliveryIdentity

SECRET = "restart-replay-secret"
CRON_ROUTES = {name: {"cron_job": "routine-a", "prompt": "{text}"} for name in ("routine", "routine-b")}


def _adapter(routes=None) -> WebhookAdapter:
    return WebhookAdapter(PlatformConfig(enabled=True, extra={
        "host": "127.0.0.1", "port": 0, "secret": SECRET, "routes": routes or CRON_ROUTES}))


async def _post_once(route: str, body: bytes, timestamp: str, routes=None, direct_deliver=None) -> tuple[int, dict]:
    """One webhook server lifetime: start on loopback, take one POST, let its effect run, stop."""
    adapter = _adapter(routes)
    if direct_deliver is not None:
        adapter._direct_deliver = direct_deliver
    assert await adapter.connect()
    port = next(iter(adapter._runner.sites))._server.sockets[0].getsockname()[1]
    signature = hmac.new(SECRET.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()
    try:
        async with aiohttp.ClientSession() as client:
            resp = await client.post(f"http://127.0.0.1:{port}/webhooks/{route}", data=body, headers={
                "X-Webhook-Timestamp": timestamp, "X-Webhook-Signature-V2": signature,
                "Content-Type": "application/json"})
            reply = await resp.json()
        await asyncio.gather(*list(adapter._background_tasks), return_exceptions=True)
    finally:
        await adapter.disconnect()
    return resp.status, reply


def _routine(home: Path):
    """A no-agent cron routine that appends a line per run; returns a run counter."""
    from cron.jobs import create_job
    fires = home / "fires.log"
    (home / "scripts").mkdir(parents=True, exist_ok=True)
    script = home / "scripts" / "fire.sh"
    script.write_text(f"#!/bin/sh\necho fired >> '{fires}'\n", encoding="utf-8")
    script.chmod(0o755)
    create_job(prompt=None, schedule="every 1000m", name="routine-a", script="fire.sh", no_agent=True,
               deliver="local")
    return lambda: len(fires.read_text(encoding="utf-8-sig").splitlines()) if fires.exists() else 0


def _delivery() -> tuple[bytes, str]:
    return json.dumps({"text": "deploy finished"}).encode(), str(int(time.time()))


@pytest.mark.platforms("posix")  # the routine is a /bin/sh script
@pytest.mark.asyncio
async def test_replay_after_restart_returns_receipt_without_second_run():
    runs = _routine(Path(os.environ["HERMES_HOME"]))
    body, timestamp = _delivery()
    first = await _post_once("routine", body, timestamp)
    assert first[0] == 202 and runs() == 1, (first, runs())
    # A fresh server instance (empty memory) sees the same signed delivery inside its window.
    replay = await _post_once("routine", body, timestamp)
    assert replay == (200, {"status": "duplicate", "delivery_id": first[1]["delivery_id"]})
    assert runs() == 1
    # Receipts are per route: another routine's route with the same delivery id still runs.
    other = await _post_once("routine-b", body, timestamp)
    assert other[0] == 202 and runs() == 2, (other, runs())


@pytest.mark.platforms("posix")  # the routine is a /bin/sh script
@pytest.mark.asyncio
@pytest.mark.parametrize("ledger", ["{not json", "[]", '{"7:routine:sha256:x": null}', '{"7:routine:sha256:x": true}'])
async def test_unparseable_ledger_refuses_instead_of_rerunning(ledger):
    home = Path(os.environ["HERMES_HOME"])
    runs = _routine(home)
    body, timestamp = _delivery()
    assert (await _post_once("routine", body, timestamp))[0] == 202 and runs() == 1
    # The ledger that held this delivery's receipt is damaged; a replay must not be taken as new.
    (home / webhook_replay.LEDGER_FILENAME).write_text(ledger, encoding="utf-8")
    replay = await _post_once("routine", body, timestamp)
    assert replay == (503, {"error": "Replay receipt unavailable; retry this delivery"})
    assert runs() == 1
    assert (home / webhook_replay.LEDGER_FILENAME).read_text(encoding="utf-8") == ledger


@pytest.mark.asyncio
async def test_retry_overlapping_a_failed_receipt_write_is_still_processed(monkeypatch, tmp_path):
    adapter = _adapter()
    identity = _WebhookDeliveryIdentity.from_parts(None, "routine", "sha256:abc")
    entered, release, calls = threading.Event(), threading.Event(), []
    real_claim = webhook_replay.claim

    def claim(*args):
        calls.append(args)
        if len(calls) == 1:  # the original's receipt write stalls, then fails
            entered.set()
            release.wait(5)
            raise OSError("disk full")
        return real_claim(*args)

    monkeypatch.setattr(webhook_replay, "claim", claim)
    original = asyncio.create_task(adapter._claim_non_durable_delivery(identity, tmp_path, time.time()))
    await asyncio.to_thread(entered.wait, 5)
    retry = asyncio.create_task(adapter._claim_non_durable_delivery(identity, tmp_path, time.time()))
    for _ in range(5):  # let the retry reach its claim while the original's write is still stalled
        await asyncio.sleep(0)
    release.set()
    first, second = await original, await retry
    assert first is not None and first.status == 503
    assert second is None  # the retry claims the delivery itself; nobody was told "duplicate"


@pytest.mark.asyncio
async def test_deliver_only_502_is_retryable_after_restart():
    routes = {"notify": {"deliver_only": True, "deliver": "telegram", "deliver_extra": {"chat_id": "1"},
                         "prompt": "{text}"}}
    body, timestamp = _delivery()

    async def rejected(prompt, delivery):
        return SendResult(success=False, error="target down")

    async def delivered(prompt, delivery):
        return SendResult(success=True)

    failed = await _post_once("notify", body, timestamp, routes, rejected)
    assert failed[0] == 502, failed
    retried = await _post_once("notify", body, timestamp, routes, delivered)
    assert retried[0] == 200 and retried[1]["status"] == "delivered", retried


@pytest.mark.asyncio
async def test_replay_after_restart_keeps_the_receipt_expiry(tmp_path):
    identity = _WebhookDeliveryIdentity.from_parts(None, "routine", "sha256:abc")
    accepted_at = 1_000_000.0
    assert webhook_replay.claim(tmp_path, "routine", "sha256:abc", accepted_at, 3600).fresh
    restarted = _adapter()
    replay = await restarted._claim_non_durable_delivery(identity, tmp_path, accepted_at + 3599)
    assert replay is not None and json.loads(replay.body)["status"] == "duplicate"
    # The receipt expires an hour after the original delivery, not an hour after the replay.
    assert await restarted._claim_non_durable_delivery(identity, tmp_path, accepted_at + 3600) is None


@pytest.mark.asyncio
async def test_retry_overlapping_receipt_release_cannot_restore_stale_receipt(monkeypatch, tmp_path):
    adapter = _adapter()
    identity = _WebhookDeliveryIdentity.from_parts(None, "notify", "sha256:rel")
    now = time.time()
    assert await adapter._claim_non_durable_delivery(identity, tmp_path, now) is None
    entered, proceed = threading.Event(), threading.Event()
    real_release = webhook_replay.release

    def slow_release(*args):
        entered.set()
        proceed.wait(5)
        return real_release(*args)

    monkeypatch.setattr(webhook_replay, "release", slow_release)
    monkeypatch.setattr("gateway.platforms.webhook.get_hermes_home", lambda: tmp_path)
    releasing = asyncio.create_task(adapter._release_deliveries(None, "notify", ("sha256:rel",)))
    await asyncio.to_thread(entered.wait, 5)
    retry = asyncio.create_task(adapter._claim_non_durable_delivery(identity, tmp_path, now + 1))
    for _ in range(5):
        await asyncio.sleep(0)
    proceed.set()
    await releasing
    assert await retry is None  # retry waits for disk+memory release and proceeds, never 200 duplicate


@pytest.mark.asyncio
async def test_coalesce_fallback_admission_503_releases_receipt():
    routes = {"events": {"prompt": "{text}", "coalesce": {"key": "{missing.field}", "window_seconds": 30}}}
    body, timestamp = _delivery()
    first = await _post_once("events", body, timestamp, routes)
    assert first[0] == 503, first  # no runner -> admission unavailable
    second = await _post_once("events", body, timestamp, routes)
    assert second[0] == 503, second  # receipt was released, so retry is not answered 200 duplicate
