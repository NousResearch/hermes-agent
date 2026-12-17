"""A signed delivery replayed after the webhook server restarts must not run a routine twice."""
import asyncio
import hashlib
import hmac
import json
import os
import time
from pathlib import Path

import aiohttp
import pytest

from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter

SECRET = "restart-replay-secret"


async def _post_once(route: str, body: bytes, timestamp: str) -> tuple[int, dict]:
    """One webhook server lifetime: start on loopback, take one POST, let its effect run, stop."""
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={
        "host": "127.0.0.1", "port": 0, "secret": SECRET,
        "routes": {name: {"cron_job": "routine-a", "prompt": "{text}"} for name in ("routine", "routine-b")}}))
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


@pytest.mark.platforms("posix")  # the routine is a /bin/sh script
@pytest.mark.asyncio
async def test_replay_after_restart_returns_receipt_without_second_run():
    from cron.jobs import create_job
    home = Path(os.environ["HERMES_HOME"])
    fires = home / "fires.log"
    (home / "scripts").mkdir(parents=True, exist_ok=True)
    script = home / "scripts" / "fire.sh"
    script.write_text(f"#!/bin/sh\necho fired >> '{fires}'\n", encoding="utf-8")
    script.chmod(0o755)
    create_job(prompt=None, schedule="every 1000m", name="routine-a", script="fire.sh", no_agent=True,
               deliver="local")
    body, timestamp = json.dumps({"text": "deploy finished"}).encode(), str(int(time.time()))

    def runs() -> int:
        return len(fires.read_text(encoding="utf-8-sig").splitlines()) if fires.exists() else 0

    first = await _post_once("routine", body, timestamp)
    assert first[0] == 202 and runs() == 1, (first, runs())
    # A fresh server instance (empty memory) sees the same signed delivery inside its window.
    replay = await _post_once("routine", body, timestamp)
    assert replay == (200, {"status": "duplicate", "delivery_id": first[1]["delivery_id"]})
    assert runs() == 1
    # Receipts are per route: another routine's route with the same delivery id still runs.
    other = await _post_once("routine-b", body, timestamp)
    assert other[0] == 202 and runs() == 2, (other, runs())
