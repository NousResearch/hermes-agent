"""Tests for the Chronos cron-fire webhook (POST /api/cron/fire) — Phase 4E.2.

The webhook authenticates a NAS-minted JWT via the pluggable fire-verifier
(NOT API_SERVER_KEY), then runs the job via the resolved provider's fire_due in
the background, returning 202. These tests monkeypatch the verifier and
resolve_cron_scheduler — the verifier itself is tested with real crypto in
test_chronos_verify.py.
"""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter, cors_middleware
from tests.chronos_fixtures import ROOT_CHRONOS, enter_stale_profile

_MOD = "gateway.platforms.api_server"


def _make_adapter() -> APIServerAdapter:
    return APIServerAdapter(PlatformConfig(enabled=True, extra={"key": "sk-secret"}))


def _create_app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application(middlewares=[cors_middleware])
    app["api_server_adapter"] = adapter
    app.router.add_post("/api/cron/fire", adapter._handle_cron_fire)
    return app


@pytest.fixture
def adapter():
    return _make_adapter()


class _SpyProvider:
    """Records durable admission and claimed dispatch calls."""

    def __init__(self):
        self.claimed = []
        self.fired = []

    def claim_fire(self, job_id):
        self.claimed.append(job_id)
        return {"id": job_id, "execution_id": f"exec-{job_id}"}

    def fire_claimed(self, job, *, adapters=None, loop=None):
        self.fired.append(job["id"])
        return True


@pytest.mark.asyncio
async def test_valid_fire_reservation_blocks_drain_before_body_and_task(adapter, monkeypatch):
    runner = SimpleNamespace(_draining=False, _external_drain_active=False)
    body_started = asyncio.Event()
    release_body = asyncio.Event()
    fired = threading.Event()
    release_fire = threading.Event()

    class BlockingProvider:
        def claim_fire(self, job_id):
            return {"id": job_id, "execution_id": "exec-1"}

        def fire_claimed(self, job, *, adapters=None, loop=None):
            fired.set()
            release_fire.wait(timeout=2)
            return True

    original_json = web.Request.json

    async def delayed_json(request):
        body_started.set()
        await release_body.wait()
        return await original_json(request)

    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", BlockingProvider)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )
    app = _create_app(adapter)
    with patch("gateway.run._gateway_runner_ref", lambda: runner), patch.object(
        web.Request, "json", delayed_json
    ):
        async with TestClient(TestServer(app)) as cli:
            request_task = asyncio.create_task(
                cli.post(
                    "/api/cron/fire",
                    headers={"Authorization": "Bearer good"},
                    json={"job_id": "abc123"},
                )
            )
            await body_started.wait()
            assert adapter.active_agent_work_count() == 1

            release_body.set()
            response = await request_task
            assert response.status == 202
            await asyncio.to_thread(fired.wait, 2)
            assert adapter.active_agent_work_count() == 1
            release_fire.set()
            for _ in range(50):
                if adapter.active_agent_work_count() == 0:
                    break
                await asyncio.sleep(0.01)

    assert adapter.active_agent_work_count() == 0


@pytest.mark.asyncio
async def test_admission_failure_is_retryable_and_never_dispatches(adapter, monkeypatch):
    class FailingProvider(_SpyProvider):
        def claim_fire(self, job_id):
            raise OSError("ledger unavailable")

    provider = FailingProvider()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: provider)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        response = await cli.post(
            "/api/cron/fire",
            headers={"Authorization": "Bearer good"},
            json={"job_id": "abc123"},
        )

    assert response.status == 503
    assert provider.fired == []
    assert adapter.active_agent_work_count() == 0


@pytest.mark.asyncio
async def test_accepted_response_waits_for_durable_admission(adapter, monkeypatch):
    claim_started = threading.Event()
    release_claim = threading.Event()

    class BlockingAdmissionProvider(_SpyProvider):
        def claim_fire(self, job_id):
            claim_started.set()
            release_claim.wait(timeout=2)
            return super().claim_fire(job_id)

    provider = BlockingAdmissionProvider()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: provider)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        request_task = asyncio.create_task(
            cli.post(
                "/api/cron/fire",
                headers={"Authorization": "Bearer good"},
                json={"job_id": "abc123"},
            )
        )
        assert await asyncio.to_thread(claim_started.wait, 2)
        await asyncio.sleep(0)
        assert not request_task.done()

        release_claim.set()
        response = await request_task
        # The 202 guarantees durable ADMISSION only — the fire itself runs as
        # tracked background work, so wait for it to actually land (fast
        # locally, but CI scheduling can lose this race).
        for _ in range(200):
            if provider.fired:
                break
            await asyncio.sleep(0.01)

    assert response.status == 202
    assert provider.claimed == ["abc123"]
    assert provider.fired == ["abc123"]


@pytest.mark.asyncio
async def test_missing_job_id_400(adapter, monkeypatch):
    """Valid token but no job_id → 400, no fire."""
    spy = _SpyProvider()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: spy)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post("/api/cron/fire",
                              headers={"Authorization": "Bearer good"},
                              json={})
        assert resp.status == 400
    assert spy.fired == []


@pytest.mark.asyncio
async def test_fire_does_not_require_api_server_key(adapter, monkeypatch):
    """The fire endpoint must NOT gate on API_SERVER_KEY — auth is the NAS-JWT.
    A request with NO API key header but a valid fire token still succeeds."""
    spy = _SpyProvider()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: spy)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        # Bearer is the FIRE token, not the API_SERVER_KEY "sk-secret".
        resp = await cli.post("/api/cron/fire",
                              headers={"Authorization": "Bearer nas-jwt"},
                              json={"job_id": "j9"})
        assert resp.status == 202
    for _ in range(50):
        if spy.fired:
            break
        await asyncio.sleep(0.01)
    assert spy.fired == ["j9"]


@pytest.mark.asyncio
async def test_sync_verifier_runs_off_the_event_loop(adapter, monkeypatch):
    """The verifier resolves the signing key from a JWKS URL — a synchronous
    HTTP GET on a cache miss. It must run via asyncio.to_thread, NOT inline on
    the event loop, or a slow/rate-limited portal stalls every other adapter
    sharing the loop. Proof: the sync verifier executes on a worker thread, not
    the loop thread.
    """
    loop_thread_id = threading.get_ident()
    seen = {}

    def blocking_verifier(**kw):
        seen["thread_id"] = threading.get_ident()
        return {"purpose": "cron_fire"}

    spy = _SpyProvider()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: spy)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: blocking_verifier,
    )

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post("/api/cron/fire",
                              headers={"Authorization": "Bearer good"},
                              json={"job_id": "off-loop"})
        assert resp.status == 202

    # If the verifier had run inline on the loop, its thread id would equal the
    # loop thread's; to_thread puts it on a distinct worker thread.
    assert seen["thread_id"] != loop_thread_id


@pytest.mark.asyncio
async def test_crashing_verifier_fails_closed_401(adapter, monkeypatch):
    """A verifier that raises must be treated as a rejection (401), never admit
    the fire, and never surface as a 500 — this is the only inbound that can
    trigger remote job execution, so it fails closed.
    """
    spy = _SpyProvider()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: spy)

    def exploding_verifier(**kw):
        raise RuntimeError("JWKS endpoint unreachable")

    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: exploding_verifier,
    )

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post("/api/cron/fire",
                              headers={"Authorization": "Bearer boom"},
                              json={"job_id": "abc123"})
        assert resp.status == 401

    await asyncio.sleep(0.05)
    assert spy.fired == []


@pytest.mark.asyncio
async def test_profile_gateway_verifies_fires_against_the_root_chronos_keys(adapter, monkeypatch, tmp_path):
    """A gateway launched as a profile whose config.yaml holds another agent's Chronos keys must
    check THIS machine's audience, JWKS and issuer, which NAS seeds into the root config only."""
    enter_stale_profile(tmp_path, monkeypatch)
    seen = {}

    def recording_verifier(**kw):  # records what it was asked to check, then rejects (None)
        seen.update(kw)

    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: recording_verifier,
    )

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post("/api/cron/fire",
                              headers={"Authorization": "Bearer tok"},
                              json={"job_id": "abc123"})
        assert resp.status == 401

    assert seen == {
        "token": "tok",
        "expected_audience": ROOT_CHRONOS["expected_audience"],
        "jwks_or_key": ROOT_CHRONOS["nas_jwks_url"],
        "issuer": ROOT_CHRONOS["portal_url"],
    }


@pytest.mark.asyncio
async def test_async_verifier_is_awaited(adapter, monkeypatch):
    """A coroutine verifier (a future async escape-hatch) is awaited directly
    rather than dispatched to a thread — a valid async verify still fires.
    """
    spy = _SpyProvider()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: spy)

    async def async_verifier(**kw):
        return {"purpose": "cron_fire", "aud": "agent:x"}

    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: async_verifier,
    )

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post("/api/cron/fire",
                              headers={"Authorization": "Bearer good"},
                              json={"job_id": "async-ok"})
        assert resp.status == 202

    for _ in range(50):
        if spy.fired:
            break
        await asyncio.sleep(0.01)
    assert spy.fired == ["async-ok"]


@pytest.mark.asyncio
async def test_fire_passes_live_adapters_to_provider(adapter, monkeypatch):
    """The fire webhook must hand the gateway's live adapters to fire_due —
    delivery parity with the built-in ticker (gateway/run.py passes
    runner.adapters). Without them, relay-fronted logical platforms (whose
    ONLY send path is the live relay adapter — no native credential exists on
    the box) and E2EE platforms fail every external-provider fire with
    "platform 'X' not configured/enabled" while the same job delivers fine
    under the in-process ticker."""
    seen = {}

    class _AdapterSpyProvider:
        def fire_due(self, job_id, *, adapters=None, loop=None):
            seen["job_id"] = job_id
            seen["adapters"] = adapters
            seen["loop"] = loop
            return True

    live_adapters = {"relay": object()}
    runner = SimpleNamespace(
        _draining=False,
        _external_drain_active=False,
        adapters=live_adapters,
    )

    monkeypatch.setattr(
        "cron.scheduler_provider.resolve_cron_scheduler",
        lambda: _AdapterSpyProvider(),
    )
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )

    with patch("gateway.run._gateway_runner_ref", lambda: runner):
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post("/api/cron/fire",
                                  headers={"Authorization": "Bearer good"},
                                  json={"job_id": "with-adapters"})
            assert resp.status == 202

        for _ in range(50):
            if seen:
                break
            await asyncio.sleep(0.01)

    assert seen.get("job_id") == "with-adapters"
    assert seen.get("adapters") is live_adapters
    assert seen.get("loop") is not None




@pytest.mark.asyncio
async def test_estop_refuses_fire_before_admission_and_lifts_on_resume(adapter, monkeypatch, tmp_path):
    """`hermes pause` must stop the NAS-driven door too: 503 + Retry-After (NAS redelivers
    after `hermes resume`) and no ``claim_fire`` — a claim followed by a 503 would leave a
    claimed job that the retry and the misfire backstop both race for."""
    from agent import estop

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    estop._logged_components.clear()
    provider = _SpyProvider()
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", lambda: provider)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )

    app = _create_app(adapter)
    async with TestClient(TestServer(app)) as cli:
        estop.engage(reason="runaway fan-out")
        response = await cli.post(
            "/api/cron/fire",
            headers={"Authorization": "Bearer good"},
            json={"job_id": "abc123"},
        )
        assert response.status == 503
        assert response.headers.get("Retry-After") == "60"
        assert (await response.json())["job_id"] == "abc123"
        assert provider.claimed == [] and provider.fired == []
        assert adapter.active_agent_work_count() == 0

        estop.disengage()
        response = await cli.post(
            "/api/cron/fire",
            headers={"Authorization": "Bearer good"},
            json={"job_id": "abc123"},
        )
        assert response.status == 202
        for _ in range(50):
            if provider.fired:
                break
            await asyncio.sleep(0.01)
    assert provider.claimed == ["abc123"] and provider.fired == ["abc123"]


@pytest.mark.asyncio
async def test_redelivered_fire_for_a_slot_already_run_does_not_run_it_again(adapter, monkeypatch, tmp_path):
    """The hosted caller gives up after 10 s while the first delivery can still be waiting out a busy
    ledger; it answers 503, NAS redelivers the same ``fire_at``, and the first delivery runs anyway.
    By then the run cleared its claim and moved ``next_run_at``, so the redelivery used to claim as
    an off-tick fire and run the job a second time. Real route, store, ledger and run."""
    import json
    from datetime import timedelta

    from cron import jobs
    from cron.scheduler_provider import InProcessCronScheduler
    from hermes_time import now

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    effect = tmp_path / "effects.txt"
    (tmp_path / "scripts").mkdir()
    script = tmp_path / "scripts" / "effect.py"
    script.write_text(f"from pathlib import Path\nwith Path({str(effect)!r}).open('a') as f: f.write('x\\n')\n")
    slot = (now() - timedelta(seconds=5)).isoformat()
    (tmp_path / "cron").mkdir()
    (tmp_path / "cron" / "jobs.json").write_text(json.dumps({"jobs": [{
        "id": "nas-job", "name": "nas-job", "prompt": "", "schedule": {"kind": "interval", "minutes": 240},
        "next_run_at": slot, "enabled": True, "state": "scheduled", "script": str(script),
        "no_agent": True, "deliver": "local", "repeat": {"times": None, "completed": 0}}]}))
    monkeypatch.setattr("cron.scheduler_provider.resolve_cron_scheduler", InProcessCronScheduler)
    monkeypatch.setattr(
        "plugins.cron_providers.chronos.verify.get_fire_verifier",
        lambda: (lambda **kw: {"purpose": "cron_fire"}),
    )
    fire = {"job_id": "nas-job", "fire_at": slot}
    async with TestClient(TestServer(_create_app(adapter))) as cli:
        first = await cli.post("/api/cron/fire", headers={"Authorization": "Bearer good"}, json=fire)
        assert first.status == 202
        for _ in range(300):
            if effect.exists() and adapter.active_agent_work_count() == 0:
                break
            await asyncio.sleep(0.05)
        assert effect.read_text().splitlines() == ["x"]
        assert jobs.get_job("nas-job").get("fire_claim") is None  # the run settled

        redelivery = await cli.post("/api/cron/fire", headers={"Authorization": "Bearer good"}, json=fire)
        assert (redelivery.status, (await redelivery.json())["status"]) == (200, "duplicate")
        for _ in range(40):
            if adapter.active_agent_work_count() == 0:
                break
            await asyncio.sleep(0.05)
    assert effect.read_text().splitlines() == ["x"], "the redelivered slot ran a second time"
