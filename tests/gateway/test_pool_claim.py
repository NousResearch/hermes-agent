"""A warm-pool slot: idle without an owner, claimed once over ``POST /api/pool/claim``, no restart."""
from __future__ import annotations

import asyncio
import json
import os
import stat
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from starlette.responses import Response
from starlette.testclient import TestClient

from cron.scheduler_provider import InProcessCronScheduler
from cron.scheduler_thread import SupervisedTickerThread
from gateway import relay
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.pool_claim.apply import apply_claim
from gateway.run_api import GatewayRuntimeAPI
from gateway.run import GatewayRunner
from gateway.webapp_listener import register_control_verbs
from hermes_cli.config import load_config, load_env
from hermes_cli.pool_claim import POOL_CLAIM_SECRET_ENV, claim_marker, is_pool_unclaimed
from hermes_constants import get_process_hermes_home
from tests.gateway.status_report.support import new_credential, stamped_url

ROUTE = "/api/pool/claim"
SECRET = "pool-claim-secret-" + "x" * 32
AUTH = {"Authorization": f"Bearer {SECRET}"}
APP_URL = "https://alice--app.agents.example.com"


@pytest.fixture
def slot(monkeypatch):
    monkeypatch.setenv(POOL_CLAIM_SECRET_ENV, SECRET)
    home = get_process_hermes_home()
    monkeypatch.setattr("gateway.run._hermes_home", home)  # read at import, by an earlier test's home
    return home


@pytest.fixture
def unavailable_worker(monkeypatch):
    # The process-level test exercises real discovery. Keep these synthetic logins offline.
    worker = Mock(side_effect=RuntimeError("can't start new thread"))
    monkeypatch.setattr("hermes_cli.cloud_agents.machines.spawn_context_thread", worker)
    return worker


@pytest.fixture
def client(monkeypatch, unavailable_worker):
    # No other HTTP routes or user session are present. Exercise the real gateway entry point.
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.__dict__.update(session_runtime_descriptor={"state": "ready"}, _draining=False,
                           webapp_status={"state": "serving"})
    monkeypatch.setattr(runner, "_spawn_supervised", lambda *_: None)
    monkeypatch.setattr(runner, "_log_scale_to_zero_not_armed_reason", lambda: None)
    monkeypatch.setattr(runner, "_scale_to_zero_active_messaging_platforms", list)
    monkeypatch.setattr("gateway.pool_claim.apply._connect_relay", AsyncMock())
    monkeypatch.setattr("gateway.pool_claim.apply._swap_cron_scheduler", AsyncMock())
    return TestClient(GatewayRuntimeAPI(Response(status_code=401), runner, None), base_url=APP_URL)


def test_only_an_unclaimed_slots_own_secret_opens_the_route(client, monkeypatch):
    assert client.post(ROUTE, headers=AUTH, json={}).status_code == 404  # an ordinary instance
    monkeypatch.setenv(POOL_CLAIM_SECRET_ENV, "short")
    assert client.post(ROUTE, headers={"Authorization": "Bearer short"}, json={}).status_code == 404

    monkeypatch.setenv(POOL_CLAIM_SECRET_ENV, SECRET)
    for bearer in ("", "wrong", "x" * 64):
        assert client.post(ROUTE, headers={"Authorization": f"Bearer {bearer}"}, json={}).status_code == 401
    assert client.get("/api/env", headers=AUTH).status_code == 401  # and the secret opens nothing else
    assert not claim_marker().exists()


@pytest.mark.asyncio
async def test_private_slot_probe_follows_the_running_listener(client, slot):
    from gateway.control_socket import GatewayControlServer, query_gateway_control

    runner = client.app.runner
    server = GatewayControlServer(slot)
    register_control_verbs(runner, slot, server)
    assert await server.start()
    try:
        async def status():
            return await asyncio.to_thread(query_gateway_control, slot, "webapp-status", params={"pool": True}, timeout=5)

        for state, draining in [("starting", False), ("draining", False), ("ready", True)]:
            runner.session_runtime_descriptor["state"], runner._draining = state, draining
            assert await status() == {"state": "serving"}
            assert client.post(ROUTE, headers=AUTH, json={}).status_code == 503
        runner.session_runtime_descriptor["state"], runner._draining = "ready", False
        runner.webapp_status["state"] = "off"
        assert await status() == {"state": "off"}
        runner.webapp_status["state"] = "serving"
        assert await status() == {"state": "serving", "pool_claim": True}
        claim_marker().touch()
        assert await status() == {"state": "serving"}
    finally:
        await server.stop()


def test_claim_requires_a_serving_slot_and_valid_body(client, slot):
    runner = client.app.runner
    runner.webapp_status["state"] = "off"
    assert client.post(ROUTE, headers=AUTH, json={}).status_code == 404
    runner.webapp_status["state"] = "serving"
    assert client.get(ROUTE, headers=AUTH).status_code == 404
    assert client.post(ROUTE, headers=AUTH, content=b"x" * 1048577).status_code == 413
    invalid = client.post(ROUTE, headers=AUTH, json={"unknown": SECRET})
    assert invalid.status_code == 422 and SECRET not in invalid.text
    assert not claim_marker().exists()


def test_a_claim_writes_the_owner_and_closes_the_route(client, slot, monkeypatch, unavailable_worker):
    (slot / "config.yaml").write_text("max_concurrent_sessions: 4\n", encoding="utf-8")
    (slot / "SOUL.md").write_text("stock", encoding="utf-8")
    (slot / "auth.json").write_text("{}", encoding="utf-8")  # whatever the slot wrote for itself gives way
    assert load_config()["max_concurrent_sessions"] == 4  # the cached config the claim must show through
    agent_pass = new_credential()
    monkeypatch.setenv("GATEWAY_STATUS_REPORT_URL", stamped_url(agent_pass))
    monkeypatch.setenv("HERMES_SCALE_TO_ZERO", "1")
    monkeypatch.setenv("GATEWAY_RELAY_WAKE_URL", "https://alice.agents.example.com")
    runner = client.app.runner
    names = []
    monkeypatch.setattr(runner, "_spawn_supervised", lambda _, name: names.append(name))
    login = {"nous": {"access_token": "access", "refresh_token": "refresh"}}

    response = client.post(ROUTE, headers=AUTH, json={
        "auth_json": {"active_provider": "nous", "providers": login}, "env": {"POOL_USER_KEY": "value"},
        "config": {"webapp": {"public_url": APP_URL}, "gateway": {"relay_display_name": "Alice"}},
        "soul": "claimed"})

    assert (response.status_code, response.json()) == (200, {"ok": True})
    unavailable_worker.assert_called_once()  # discovery failure cannot undo a committed claim
    assert names.count("scale_to_zero_watcher") == names.count("status_report_watcher") == 1
    assert runner._status_reporter._target.credential == agent_pass

    assert not [path for path in slot.rglob("*") if path.is_file() and agent_pass.encode() in path.read_bytes()]
    assert json.loads((slot / "auth.json").read_text(encoding="utf-8"))["providers"] == login
    if os.name != "nt":
        assert stat.S_IMODE((slot / "auth.json").stat().st_mode) == 0o600
    assert load_env()["POOL_USER_KEY"] == "value"
    config = load_config()
    assert (config["max_concurrent_sessions"], config["webapp"]["public_url"]) == (4, APP_URL)
    assert (slot / "SOUL.md").read_text(encoding="utf-8") == "claimed"
    assert relay.relay_display_name() == "Alice"
    assert client.post(ROUTE, headers=AUTH, json={}).status_code == 404  # single use


@pytest.mark.parametrize("lock, setting, locked", [
    ("hermes_cli.config.get_managed_system", {"env": {"POOL_USER_KEY": "value"}}, "POOL_USER_KEY"),
    ("hermes_cli.config.get_managed_system", {"config": {"webapp": {"public_url": APP_URL}}}, "config.yaml"),
    ("hermes_cli.managed_scope.load_managed_env", {"env": {"POOL_USER_KEY": "value"}}, "POOL_USER_KEY"),
    ("hermes_cli.managed_scope.load_managed_config", {"config": {"webapp": {"public_url": APP_URL}}},
     "webapp.public_url"),
    # A pin also locks what sits above it and under it: both lose to the pinned value at load.
    ("hermes_cli.managed_scope.load_managed_config", {"config": {"model": "vendor/model"}}, "model"),
    ("hermes_cli.managed_scope.load_managed_config", {"config": {"webapp": {"public_url": {"host": "x"}}}},
     "webapp.public_url.host")])
def test_a_claim_naming_a_locked_setting_is_refused_before_anything_is_written(
        client, slot, monkeypatch, lock, setting, locked):
    """The writers refuse a locked setting by returning: unasked, the claim would answer ok without it."""
    pins = {"POOL_USER_KEY": "pinned", "webapp": {"public_url": "https://pinned.example.com"},
            "model": {"default": "pinned/model"}}
    monkeypatch.setattr(lock, lambda *_, **__: pins)

    response = client.post(ROUTE, headers=AUTH, json={"soul": "claimed", **setting})

    assert response.status_code == 409 and locked in response.json()["detail"]
    assert not claim_marker().exists() and not (slot / "SOUL.md").exists()
    assert client.post(ROUTE, headers=AUTH, json={"soul": "claimed"}).status_code == 200  # still claimable


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    {"env": {"HERMES_CONFIG_BACKEND": "missing_backend"}, "config": {"model": "test"}},
    {"soul": "owner"},
])
async def test_a_failed_claim_stops_and_cannot_restart_or_be_reused(
        client, slot, monkeypatch, caplog, body, unavailable_worker):
    from gateway.restart import GATEWAY_FATAL_CONFIG_EXIT_CODE
    from gateway.run_bootstrap import start_gateway

    client.app.runner._shutdown_event = asyncio.Event()
    monkeypatch.setenv("HERMES_CONFIG_BACKEND", "file")
    if "env" not in body:
        monkeypatch.setattr("gateway.pool_claim.apply._swap_cron_scheduler", AsyncMock(side_effect=TimeoutError))
    response = client.post(ROUTE, headers=AUTH, json=body)
    assert response.status_code == 502 and "missing_backend" not in response.text + caplog.text
    assert client.app.runner._shutdown_event.is_set() and is_pool_unclaimed()
    unavailable_worker.assert_not_called()
    assert client.post(ROUTE, headers=AUTH, json={}).status_code == 404
    with pytest.raises(SystemExit) as error:
        await start_gateway()
    assert error.value.code == GATEWAY_FATAL_CONFIG_EXIT_CODE


def test_an_unclaimed_slot_waits_to_connect_sleep_and_report(slot, monkeypatch):
    monkeypatch.setenv("GATEWAY_RELAY_URL", "wss://relay.example.com/relay")
    monkeypatch.setenv("HERMES_SCALE_TO_ZERO", "1")
    monkeypatch.setenv("GATEWAY_RELAY_WAKE_URL", "https://alice.agents.example.com")
    monkeypatch.setenv("GATEWAY_STATUS_REPORT_URL", stamped_url(new_credential()))
    monkeypatch.setattr(relay, "_resolve_relay_identity_token", lambda: pytest.fail("asked for a login"))
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner._failed_platforms = {}
    names = []
    monkeypatch.setattr(runner, "_spawn_supervised", lambda _, name, **kw: names.append(name))
    monkeypatch.setattr(runner, "_spawn_reconnect_watcher", lambda: None)
    monkeypatch.setattr(runner, "_scale_to_zero_active_messaging_platforms", list)
    relay_config = PlatformConfig(enabled=True)
    runner._start_spawn_background_watchers()
    assert not relay.self_provision_relay() and not relay.relay_provision_pending()
    assert not runner._primary_platform_wanted(Platform.RELAY, relay_config)
    assert not {"scale_to_zero_watcher", "status_report_watcher"}.intersection(names)

    claim_marker().touch()
    runner._start_spawn_background_watchers()
    assert relay.relay_provision_pending() and runner._primary_platform_wanted(Platform.RELAY, relay_config)
    assert names.count("scale_to_zero_watcher") == names.count("status_report_watcher") == 1


@pytest.mark.asyncio
async def test_apply_claim_brings_the_running_gateway_in_line(slot, monkeypatch, unavailable_worker):
    from plugins.cron_providers.chronos import ChronosCronScheduler

    (slot / "auth.json").write_text(json.dumps({"version": 1, "active_provider": "nous", "providers": {
        "nous": {"access_token": "access", "refresh_token": "refresh"}}}), encoding="utf-8")
    (slot / "config.yaml").write_text(
        "cron:\n  provider: chronos\n  chronos:\n    portal_url: https://portal.example.com\n"
        f"    callback_url: https://alice.agents.example.com/api/cron/fire\nwebapp:\n  public_url: {APP_URL}\n",
        encoding="utf-8")
    # A setting the claim just persisted.
    (slot / ".env").write_text("GATEWAY_RELAY_WAKE_URL=https://alice.agents.example.com\n", encoding="utf-8")
    monkeypatch.setenv("GATEWAY_RELAY_WAKE_URL", "")
    steps, tasks = [], []
    monkeypatch.setattr(ChronosCronScheduler, "reconcile", lambda self: None)
    monkeypatch.setattr(relay, "self_provision_relay", lambda: steps.append("provision"))
    monkeypatch.setattr(relay, "register_relay_adapter", lambda: steps.append("register"))

    async def reconcile(_profile, *, reason):
        steps.append(reason)

    ticker_stop = threading.Event()
    ticker = threading.Thread(target=ticker_stop.wait, daemon=True)
    ticker.start()
    runner = SimpleNamespace(
        config=GatewayConfig(), adapters={}, _start_owner_watchers=lambda: steps.append("watchers"),
        _cron_provider=InProcessCronScheduler(), _cron_ticker_stop=ticker_stop, _cron_thread=ticker,
        _retain_background_task=tasks.append,
        _on_relay_provisioned=lambda: None, reconcile_profile_platforms=reconcile,
        _start_relay_provision_retry=lambda: steps.append("retry"))

    await apply_claim(runner)
    await asyncio.gather(*tasks)

    assert relay.relay_wake_url() == "https://alice.agents.example.com"
    assert ticker_stop.is_set() and not ticker.is_alive()  # the built-in ticker is gone before the next starts
    assert runner._cron_provider.name == "chronos" and not runner._cron_ticker_stop.is_set()
    assert isinstance(runner._cron_thread, SupervisedTickerThread)  # the one housekeeping watches from now on
    assert steps == ["watchers", "provision", "register", "pool-claim", "retry"]


def test_housekeeping_restarts_the_scheduler_a_claim_swapped_in(monkeypatch):
    import gateway.run as gateway_run

    class OneTick(threading.Event):
        def wait(self, timeout=None):
            self.set()
            return True

    starts, stop = [], threading.Event()

    def failing_start(_stop):
        starts.append(1)
        raise RuntimeError("could not arm")

    monkeypatch.setattr(threading, "excepthook", lambda _args: None)
    boot = SupervisedTickerThread(lambda _stop: None, args=(stop,), stop_event=stop)
    swapped = SupervisedTickerThread(failing_start, args=(stop,), stop_event=stop)
    swapped.start()
    swapped.join(5)

    gateway_run._start_gateway_housekeeping(
        OneTick(), interval=0, cron_thread=boot, runner=SimpleNamespace(_cron_thread=swapped))
    swapped.join(5)
    assert len(starts) == 2
